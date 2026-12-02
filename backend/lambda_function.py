from __future__ import annotations

import base64
import json
import math
import os
import re
import time
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

SERVICE_NAME = "충남대학교 학사·장학 안내 RAG 챗봇 테스트 API"

DEFAULT_REGION = "ap-northeast-2"
DEFAULT_DOCS_BUCKET = "cnu-chatbot-docs-hjk"
DEFAULT_VECTOR_BUCKET = "cnu-chatbot-vectors-hjk"
DEFAULT_VECTOR_INDEX = "cnu-docs-index"
DEFAULT_EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"
DEFAULT_CHAT_MODEL_ID = "global.anthropic.claude-sonnet-4-6"

EMBED_DIMENSIONS = 1024
EMBED_NORMALIZE = True
VECTOR_TOP_K = 5
EVIDENCE_DISTANCE_THRESHOLD = 0.80
SOURCE_DISTANCE_THRESHOLD = 0.78
MAX_SOURCES = 4
SNIPPET_MAX_LEN = 140
CHAT_TEMPERATURE = 0.1
CHAT_MAX_TOKENS = 1024

NO_EVIDENCE_TOKEN = "NO_EVIDENCE"
NO_EVIDENCE_ANSWER = (
    "죄송합니다. 현재 등록된 학사 안내 문서에서 해당 질문에 대한 근거를 찾을 수 없습니다. "
    "정확한 확인을 위해 학생지원팀(042-0000-0000)으로 문의해 주세요."
)

SYSTEM_PROMPT = (
    "당신은 충남대학교 학사·장학·졸업 안내 AI 챗봇입니다. "
    "반드시 제공된 [참고 문서]의 내용에만 근거하여 학생에게 친절하고 명확하게 한국어로 답변하세요. "
    "문서에 없는 내용을 추측하거나 지어내지 마세요. "
    "제공된 문서에 질문에 답할 근거가 전혀 없다면 다른 설명 없이 정확히 'NO_EVIDENCE'라고만 출력하세요."
)

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type,Authorization,X-Amz-Date,X-Api-Key,X-Amz-Security-Token",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
    "Content-Type": "application/json; charset=utf-8",
}

_CHUNK_HEADER_RE = re.compile(r"^\[문서:\s*[^\]]*\]\s*\n?")


def _get_env(name: str, default: str) -> str:
    """환경변수를 읽고 미설정/빈 문자열이면 기본값을 반환합니다."""
    value = os.environ.get(name)
    if value is None:
        return default
    stripped = value.strip()
    return stripped if stripped else default


def _build_response(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    """CORS 헤더가 포함된 API Gateway 프록시 응답을 생성합니다."""
    return {
        "statusCode": status_code,
        "headers": dict(CORS_HEADERS),
        "body": json.dumps(body, ensure_ascii=False),
    }


def _extract_http_method(event: dict[str, Any]) -> str:
    """API Gateway v1/v2 이벤트에서 HTTP 메서드를 추출합니다."""
    method = (
        event.get("httpMethod")
        or event.get("requestContext", {}).get("http", {}).get("method")
        or ""
    )
    return str(method).strip().upper()


def _extract_path(event: dict[str, Any]) -> str:
    """API Gateway v1/v2 이벤트에서 정규화된 요청 경로를 추출합니다."""
    raw_path = (
        event.get("rawPath")
        or event.get("path")
        or event.get("resource")
        or event.get("requestContext", {}).get("http", {}).get("path")
        or ""
    )
    path = str(raw_path).split("?", 1)[0].strip()
    if not path:
        return ""
    normalized = path.rstrip("/")
    return normalized or "/"


def _count_s3_objects(s3_client: Any, bucket_name: str) -> int:
    """S3 버킷에 업로드된 문서 객체 수를 페이지네이션으로 집계합니다."""
    total_count = 0
    continuation_token = None

    while True:
        params: dict[str, Any] = {"Bucket": bucket_name}
        if continuation_token:
            params["ContinuationToken"] = continuation_token

        response = s3_client.list_objects_v2(**params)
        contents = response.get("Contents")

        if contents is not None:
            total_count += sum(
                1
                for obj in contents
                if not (obj.get("Key", "").endswith("/") and obj.get("Size", 0) == 0)
            )
        else:
            total_count += response.get("KeyCount", 0)

        if not response.get("IsTruncated"):
            break
        continuation_token = response.get("NextContinuationToken")

    return total_count


def _handle_health() -> dict[str, Any]:
    """GET /health: S3 버킷 연결 상태와 업로드된 문서 수를 반환합니다."""
    region = _get_env("AWS_REGION", DEFAULT_REGION)
    bucket_name = _get_env("DOCS_BUCKET", DEFAULT_DOCS_BUCKET)
    s3_client = boto3.client("s3", region_name=region)

    try:
        uploaded_docs_count = _count_s3_objects(s3_client, bucket_name)
        return _build_response(
            200,
            {
                "status": "ok",
                "service": SERVICE_NAME,
                "region": region,
                "s3_bucket": bucket_name,
                "s3_status": "connected",
                "uploaded_docs_count": uploaded_docs_count,
            },
        )
    except (BotoCoreError, ClientError, Exception) as exc:
        print(f"Error connecting to S3 bucket '{bucket_name}': {exc}")
        return _build_response(
            500,
            {
                "status": "error",
                "service": SERVICE_NAME,
                "region": region,
                "s3_bucket": bucket_name,
                "s3_status": "error",
                "uploaded_docs_count": 0,
                "error": str(exc),
            },
        )


def _parse_chat_request(event: dict[str, Any]) -> tuple[str | None, str | None]:
    """POST /chat 요청 본문을 파싱하고 question 필드를 검증합니다."""
    if "body" in event and event["body"] is not None:
        raw_body = event["body"]
        if isinstance(raw_body, dict):
            payload = raw_body
        elif isinstance(raw_body, (str, bytes)):
            if event.get("isBase64Encoded"):
                try:
                    decoded = base64.b64decode(raw_body).decode("utf-8")
                except Exception:
                    return None, "Base64 요청 본문을 디코딩할 수 없습니다."
            else:
                decoded = (
                    raw_body.decode("utf-8") if isinstance(raw_body, bytes) else raw_body
                )

            if not decoded.strip():
                return None, "요청 본문이 비어 있습니다. question을 입력해주세요."

            try:
                payload = json.loads(decoded)
            except json.JSONDecodeError:
                return None, "올바른 JSON 형식의 요청 본문이 필요합니다."
        else:
            return None, "지원하지 않는 요청 본문 형식입니다."
    elif "question" in event:
        payload = event
    else:
        return None, "요청 본문이 비어 있습니다. question을 입력해주세요."

    if not isinstance(payload, dict):
        return None, 'JSON 객체 형식({"question": "..."})으로 요청해주세요.'

    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        return None, "질문(question)을 입력해주세요."

    return question.strip(), None


def _extract_distance(item: dict[str, Any]) -> float | None:
    """벡터 검색 항목에서 유효한 숫자형 distance를 추출합니다."""
    dist = item.get("distance")
    if isinstance(dist, (int, float)) and not isinstance(dist, bool) and math.isfinite(dist):
        return float(dist)
    return None


def _format_page(page_value: Any) -> str:
    """메타데이터의 페이지 값을 깔끔한 문자열로 정규화합니다."""
    if page_value is None:
        return ""
    if isinstance(page_value, float) and page_value.is_integer():
        return str(int(page_value))
    return str(page_value).strip()


def _strip_chunk_header(chunk_text: str) -> str:
    """적재 시 삽입된 '[문서: ... | N페이지]' 헤더를 제거한 본문을 반환합니다."""
    return _CHUNK_HEADER_RE.sub("", chunk_text or "", count=1).strip()


def _make_snippet(chunk_text: str, max_len: int = SNIPPET_MAX_LEN) -> str:
    """헤더를 제외한 청크 본문 앞부분을 최대 max_len자로 요약합니다."""
    body = _strip_chunk_header(chunk_text)
    compact = re.sub(r"\s+", " ", body).strip()
    if len(compact) <= max_len:
        return compact
    if max_len <= 3:
        return compact[:max_len]
    return compact[: max_len - 3].rstrip() + "..."


def _embed_question(
    bedrock_client: Any,
    question: str,
    model_id: str,
) -> list[float]:
    """단계 1: Bedrock Titan Embed Text v2로 질문 임베딩을 생성합니다."""
    request_body = json.dumps(
        {
            "inputText": question,
            "dimensions": EMBED_DIMENSIONS,
            "normalize": EMBED_NORMALIZE,
        },
        ensure_ascii=False,
    )
    response = bedrock_client.invoke_model(
        modelId=model_id,
        body=request_body,
        contentType="application/json",
        accept="application/json",
    )
    raw_stream = response["body"]
    raw_data = raw_stream.read() if hasattr(raw_stream, "read") else raw_stream
    if isinstance(raw_data, bytes):
        raw_data = raw_data.decode("utf-8")
    parsed = json.loads(raw_data)
    embedding = [float(v) for v in parsed.get("embedding", [])]
    if not embedding:
        raise ValueError("임베딩 모델 응답에 embedding 벡터가 비어 있습니다.")
    return embedding


def _query_similar_vectors(
    s3vectors_client: Any,
    vector_bucket: str,
    vector_index: str,
    query_embedding: list[float],
    top_k: int = VECTOR_TOP_K,
) -> list[dict[str, Any]]:
    """단계 2: Amazon S3 Vectors에서 유사도 상위 청크를 검색합니다."""
    response = s3vectors_client.query_vectors(
        vectorBucketName=vector_bucket,
        indexName=vector_index,
        queryVector={"float32": query_embedding},
        topK=top_k,
        returnMetadata=True,
        returnDistance=True,
    )
    vectors = response.get("vectors") or []
    return sorted(
        vectors,
        key=lambda item: (
            _extract_distance(item)
            if _extract_distance(item) is not None
            else float("inf")
        ),
    )


def _build_context(vectors: list[dict[str, Any]]) -> str:
    """검색된 상위 청크들을 [참고 문서 N: 파일명 - 페이지] 형식으로 조합합니다."""
    blocks: list[str] = []
    for item in vectors:
        metadata = item.get("metadata") or {}
        source = str(metadata.get("source") or "알 수 없는 문서").strip()
        page = _format_page(metadata.get("page")) or "?"
        page_label = page if page.endswith("페이지") else f"{page}페이지"
        body_text = _strip_chunk_header(str(metadata.get("text") or ""))
        if not body_text:
            continue
        blocks.append(f"[참고 문서 {len(blocks) + 1}: {source} - {page_label}]\n{body_text}")
    return "\n\n".join(blocks)


def _generate_answer(
    bedrock_client: Any,
    model_id: str,
    question: str,
    context_text: str,
) -> str:
    """단계 4: Bedrock Converse API로 근거 기반 한국어 답변을 생성합니다."""
    user_prompt = (
        f"[참고 문서]\n{context_text}\n\n"
        f"[사용자 질문]\n{question}\n\n"
        "위 [참고 문서]의 내용에만 근거하여 답변해 주세요."
    )
    response = bedrock_client.converse(
        modelId=model_id,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[
            {
                "role": "user",
                "content": [{"text": user_prompt}],
            }
        ],
        inferenceConfig={
            "temperature": CHAT_TEMPERATURE,
            "maxTokens": CHAT_MAX_TOKENS,
        },
    )
    content_blocks = response.get("output", {}).get("message", {}).get("content", [])
    text_parts = [
        block["text"].strip()
        for block in content_blocks
        if isinstance(block, dict) and isinstance(block.get("text"), str) and block["text"].strip()
    ]
    return "\n".join(text_parts).strip()


def _build_sources(
    vectors: list[dict[str, Any]],
    distance_threshold: float = SOURCE_DISTANCE_THRESHOLD,
    max_sources: int = MAX_SOURCES,
) -> list[dict[str, Any]]:
    """중복 출처(file_name+page)를 제거하고 distance <= 0.78 위주로 최대 4개 출처를 정리합니다."""
    ranked = sorted(
        vectors,
        key=lambda item: (
            _extract_distance(item)
            if _extract_distance(item) is not None
            else float("inf")
        ),
    )
    deduped: list[tuple[float, dict[str, Any]]] = []
    seen_keys: set[tuple[str, str]] = set()

    for item in ranked:
        distance = _extract_distance(item)
        if distance is None:
            continue
        metadata = item.get("metadata") or {}
        file_name = str(metadata.get("source") or "").strip()
        page = _format_page(metadata.get("page"))
        dedup_key = (file_name, page)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        score = round(max(0.0, min(1.0, 1.0 - distance)), 3)
        snippet = _make_snippet(str(metadata.get("text") or ""), max_len=SNIPPET_MAX_LEN)
        deduped.append(
            (
                distance,
                {
                    "file_name": file_name,
                    "page": page,
                    "score": score,
                    "snippet": snippet,
                },
            )
        )

    primary = [src for dist, src in deduped if dist <= distance_threshold]
    if primary:
        return primary[:max_sources]

    fallback = [src for dist, src in deduped if dist <= EVIDENCE_DISTANCE_THRESHOLD]
    return fallback[:max_sources]


def _no_evidence_payload() -> dict[str, Any]:
    """근거 부족 시 표준 응답 페이로드를 반환합니다."""
    return {
        "answer": NO_EVIDENCE_ANSWER,
        "sources": [],
        "grounded": False,
    }


def _log_chat_result(
    question: str,
    retrieved_count: int,
    min_distance: float | None,
    grounded: bool,
    started_at: float,
    reason: str | None = None,
) -> None:
    """CloudWatch 로그 확인용 구조화 로그를 출력합니다."""
    elapsed_ms = round((time.perf_counter() - started_at) * 1000, 1)
    log_entry: dict[str, Any] = {
        "event": "chat_completed",
        "question": question,
        "retrieved_docs": retrieved_count,
        "min_distance": round(min_distance, 4) if min_distance is not None else None,
        "grounded": grounded,
        "elapsed_ms": elapsed_ms,
    }
    if reason:
        log_entry["reason"] = reason
    print(json.dumps(log_entry, ensure_ascii=False))


def _handle_chat(event: dict[str, Any]) -> dict[str, Any]:
    """POST /chat: 질문 임베딩 -> S3 Vectors 검색 -> 근거 필터 -> Converse 답변 생성."""
    started_at = time.perf_counter()
    question, error_msg = _parse_chat_request(event)
    if error_msg or not question:
        return _build_response(400, {"error": error_msg or "질문(question)을 입력해주세요."})

    region = _get_env("AWS_REGION", DEFAULT_REGION)
    vector_bucket = _get_env("VECTOR_BUCKET", DEFAULT_VECTOR_BUCKET)
    vector_index = _get_env("VECTOR_INDEX", DEFAULT_VECTOR_INDEX)
    embed_model_id = _get_env("EMBED_MODEL_ID", DEFAULT_EMBED_MODEL_ID)
    chat_model_id = _get_env("CHAT_MODEL_ID", DEFAULT_CHAT_MODEL_ID)

    retrieved_count = 0
    min_distance: float | None = None

    try:
        bedrock_client = boto3.client("bedrock-runtime", region_name=region)
        s3vectors_client = boto3.client("s3vectors", region_name=region)

        # 단계 1: 질문 임베딩
        query_embedding = _embed_question(bedrock_client, question, embed_model_id)

        # 단계 2: 벡터 검색
        vectors = _query_similar_vectors(
            s3vectors_client=s3vectors_client,
            vector_bucket=vector_bucket,
            vector_index=vector_index,
            query_embedding=query_embedding,
            top_k=VECTOR_TOP_K,
        )
        retrieved_count = len(vectors)
        distances = [d for d in (_extract_distance(v) for v in vectors) if d is not None]
        min_distance = min(distances) if distances else None

        # 단계 3: 근거 부족 1차 필터 (LLM 호출 없이 즉시 반환)
        if not vectors or min_distance is None or min_distance > EVIDENCE_DISTANCE_THRESHOLD:
            _log_chat_result(
                question=question,
                retrieved_count=retrieved_count,
                min_distance=min_distance,
                grounded=False,
                started_at=started_at,
                reason="distance_filter",
            )
            return _build_response(200, _no_evidence_payload())

        # 단계 4: 근거 기반 답변 생성
        context_text = _build_context(vectors)
        if not context_text:
            _log_chat_result(
                question=question,
                retrieved_count=retrieved_count,
                min_distance=min_distance,
                grounded=False,
                started_at=started_at,
                reason="empty_context",
            )
            return _build_response(200, _no_evidence_payload())

        answer_text = _generate_answer(
            bedrock_client=bedrock_client,
            model_id=chat_model_id,
            question=question,
            context_text=context_text,
        )

        # 단계 5: 모델 출력 검증 및 최종 응답 JSON 구성
        if not answer_text or NO_EVIDENCE_TOKEN in answer_text.upper():
            _log_chat_result(
                question=question,
                retrieved_count=retrieved_count,
                min_distance=min_distance,
                grounded=False,
                started_at=started_at,
                reason="llm_no_evidence",
            )
            return _build_response(200, _no_evidence_payload())

        sources = _build_sources(vectors)
        _log_chat_result(
            question=question,
            retrieved_count=retrieved_count,
            min_distance=min_distance,
            grounded=True,
            started_at=started_at,
        )
        return _build_response(
            200,
            {
                "answer": answer_text,
                "sources": sources,
                "grounded": True,
            },
        )
    except (BotoCoreError, ClientError, Exception) as exc:
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 1)
        print(
            json.dumps(
                {
                    "event": "chat_error",
                    "question": question,
                    "retrieved_docs": retrieved_count,
                    "min_distance": round(min_distance, 4) if min_distance is not None else None,
                    "grounded": False,
                    "elapsed_ms": elapsed_ms,
                    "error": str(exc),
                },
                ensure_ascii=False,
            )
        )
        return _build_response(
            500,
            {
                "error": "답변 생성 중 서버 오류가 발생했습니다.",
                "detail": str(exc),
            },
        )


def lambda_handler(event: dict[str, Any] | None, context: Any) -> dict[str, Any]:
    """API Gateway 요청을 라우팅합니다 (OPTIONS, GET /health, POST /chat)."""
    event = event or {}
    http_method = _extract_http_method(event)
    path = _extract_path(event)

    if http_method == "OPTIONS":
        return _build_response(200, {"status": "ok"})

    is_health_path = path in ("", "/", "/health") or path.endswith("/health")
    is_chat_path = path in ("", "/", "/chat") or path.endswith("/chat")

    if http_method == "GET" and is_health_path:
        return _handle_health()

    if http_method == "POST" and is_chat_path:
        return _handle_chat(event)

    if not http_method:
        if "question" in event or "body" in event:
            return _handle_chat(event)
        return _handle_health()

    if path.endswith("/health") or path.endswith("/chat"):
        return _build_response(
            405,
            {"error": f"지원하지 않는 HTTP 메서드입니다: {http_method} {path}"},
        )

    return _build_response(
        404,
        {"error": f"지원하지 않는 경로입니다: {http_method} {path or '/'}"},
    )
