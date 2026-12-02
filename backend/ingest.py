"""3주차 RAG 데이터 적재 스크립트.

Amazon S3 버킷의 대학 공지/학사 문서(.pdf, .txt, .md)를 읽어 텍스트 및 표를 추출하고,
페이지별 청킹과 Bedrock Titan Embed Text v2 임베딩 생성을 거쳐
Amazon S3 Vectors 인덱스에 배치 적재한 뒤 검색 검증을 수행합니다.

실행 예시:
    python backend/ingest.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import PurePosixPath
import re
import sys
import time
from typing import Any
import unicodedata

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from pypdf import PdfReader

try:
    import pdfplumber
except ImportError:  # pragma: no cover - fallback handled at runtime
    pdfplumber = None


DEFAULT_REGION = "ap-northeast-2"
DEFAULT_DOCS_BUCKET = "cnu-chatbot-docs-hjk"
DEFAULT_VECTOR_BUCKET = "cnu-chatbot-vectors-hjk"
DEFAULT_INDEX_NAME = "cnu-docs-index"

EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
EMBEDDING_DIMENSIONS = 1024
EMBEDDING_NORMALIZE = True

CHUNK_SIZE = 700
CHUNK_OVERLAP = 150
PUT_BATCH_SIZE = 20

VERIFY_QUERY = "국가장학금 성적 기준"
VERIFY_TOP_K = 3
EXCERPT_LENGTH = 80

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

# 웹 페이지 PDF 인쇄 시 상단/하단에 자동 삽입되는 머리말/꼬리말 정리 패턴
_PRINT_HEADER_PATTERNS = (
    # 예: "2026. 11. 24. 오후 3:15 충남대학교 - 학사공지"
    re.compile(
        r"^\d{2,4}[.\-/]\s*\d{1,2}[.\-/]\s*\d{1,2}\.?,?\s*"
        r"(?:오전|오후)\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s+.*)?$"
    ),
    # 예: "11/24/26, 3:15 PM CNU Notice"
    re.compile(
        r"^\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?\s*"
        r"(?:AM|PM)(?:\s+.*)?$",
        re.IGNORECASE,
    ),
    # 예: "인쇄일시: 2026-11-24 15:15", "출력일시 : 2026.11.24"
    re.compile(r"^(?:인쇄|출력)\s*일시\s*[:：]?.*$"),
)

_PRINT_FOOTER_PATTERNS = (
    # 예: "https://plus.cnu.ac.kr/html/... 1/3" 또는 단독 URL 줄
    re.compile(r"^https?://\S+(?:\s+\d+\s*/\s*\d+)?$", re.IGNORECASE),
    # 예: "1/3", "2 / 5", "- 1 -", "Page 1 of 3"
    re.compile(r"^(?:-\s*)?\d+\s*/\s*\d+(?:\s*-)?$"),
    re.compile(r"^(?:-\s*\d+\s*-|Page\s+\d+(?:\s*(?:of|/)\s*\d+)?)$", re.IGNORECASE),
)

_CHUNK_HEADER_RE = re.compile(r"^\[문서:\s*.*?\s*\|\s*\d+페이지\]\s*\n?")
_RETRYABLE_ERROR_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "ModelTimeoutException",
    "InternalServerException",
    "RequestTimeout",
}


@dataclass
class ChunkRecord:
    key: str
    source: str
    page: int
    chunk_index: int
    text: str


@dataclass
class DocumentStats:
    doc_idx: int
    s3_key: str
    filename: str
    parser: str
    total_pages: int
    extracted_pages: int
    chunk_count: int


def _configure_stdio() -> None:
    """Windows 터미널에서도 한글 출력이 깨지지 않도록 UTF-8로 설정합니다."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _is_print_artifact_line(line: str) -> bool:
    """브라우저 PDF 인쇄 시 추가되는 URL/인쇄일시/쪽번호 머리말·꼬리말인지 판별합니다."""
    stripped = line.strip()
    if not stripped:
        return False

    # 일정 기간("~", "부터", "까지")을 포함한 본문 행은 보존
    if any(token in stripped for token in ("~", "부터", "까지")):
        return False

    for pattern in _PRINT_HEADER_PATTERNS:
        if pattern.match(stripped):
            return True
    for pattern in _PRINT_FOOTER_PATTERNS:
        if pattern.match(stripped):
            return True
    return False


def clean_page_text(raw_text: str) -> str:
    """추출 텍스트의 중복 공백/줄바꿈과 인쇄용 머리말·꼬리말을 가볍게 정리합니다."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\x00", "")

    lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.split("\n")]

    # 페이지 맨 위 최대 2개의 비어있지 않은 줄에서 인쇄 머리말/URL 제거
    checked = 0
    for idx, line in enumerate(lines):
        if not line:
            continue
        if _is_print_artifact_line(line):
            lines[idx] = ""
        checked += 1
        if checked >= 2:
            break

    # 페이지 맨 아래 최대 2개의 비어있지 않은 줄에서 하단 URL/쪽번호 제거
    checked = 0
    for idx in range(len(lines) - 1, -1, -1):
        line = lines[idx]
        if not line:
            continue
        if _is_print_artifact_line(line):
            lines[idx] = ""
        checked += 1
        if checked >= 2:
            break

    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_table(raw_table: list[list[str | None]] | None) -> str:
    """pdfplumber 표 데이터를 각 행마다 ' | ' 구분자로 읽기 좋게 정리합니다."""
    if not raw_table:
        return ""

    formatted_rows: list[str] = []
    for row in raw_table:
        if not row:
            continue
        cleaned_cells = [
            re.sub(r"\s+", " ", str(cell)).strip()
            for cell in row
            if cell is not None and re.sub(r"\s+", " ", str(cell)).strip()
        ]
        if cleaned_cells:
            formatted_rows.append(" | ".join(cleaned_cells))

    return "\n".join(formatted_rows)


def _is_meaningful_table(raw_table: list[list[str | None]] | None) -> bool:
    """페이지 전체 테두리 같은 1x1 박스를 제외하고 실제 표인지 판별합니다."""
    if not raw_table:
        return False

    non_empty_rows = 0
    non_empty_cells = 0
    max_cols = 0

    for row in raw_table:
        if not row:
            continue
        cells = [
            re.sub(r"\s+", " ", str(cell)).strip()
            for cell in row
            if cell is not None and re.sub(r"\s+", " ", str(cell)).strip()
        ]
        if cells:
            non_empty_rows += 1
            non_empty_cells += len(cells)
            max_cols = max(max_cols, len(cells))

    return non_empty_cells >= 2 and (non_empty_rows >= 2 or max_cols >= 2)


def _char_inside_bboxes(
    obj: dict[str, Any],
    bboxes: list[tuple[float, float, float, float]],
    tolerance: float = 1.0,
) -> bool:
    """문자 객체의 중심점이 표 영역(bbox) 내부에 포함되는지 확인합니다."""
    if obj.get("object_type") != "char":
        return False

    cx = (float(obj["x0"]) + float(obj["x1"])) / 2.0
    cy = (float(obj["top"]) + float(obj["bottom"])) / 2.0

    for x0, top, x1, bottom in bboxes:
        if (x0 - tolerance) <= cx <= (x1 + tolerance) and (top - tolerance) <= cy <= (
            bottom + tolerance
        ):
            return True
    return False


def _extract_pdfplumber_page(page: Any) -> str:
    """pdfplumber 페이지에서 일반 텍스트와 표를 자연스러운 읽기 순서로 통합 추출합니다."""
    found_tables = page.find_tables() or []
    valid_tables: list[tuple[tuple[float, float, float, float], str]] = []

    for table in found_tables:
        raw_table = table.extract()
        if not _is_meaningful_table(raw_table):
            continue
        formatted = format_table(raw_table)
        if formatted:
            valid_tables.append((tuple(table.bbox), formatted))

    # 표가 없는 페이지는 일반 텍스트만 추출
    if not valid_tables:
        return clean_page_text(page.extract_text() or "")

    # 표와 표 밖 텍스트를 위에서 아래로 자연스럽게 배치 (표 텍스트 중복 방지)
    try:
        valid_tables.sort(key=lambda item: (item[0][1], item[0][0]))
        table_bboxes = [bbox for bbox, _ in valid_tables]

        px0, ptop, px1, pbottom = (float(v) for v in page.bbox)
        non_table_page = page.filter(
            lambda obj: not _char_inside_bboxes(obj, table_bboxes)
        )

        segments: list[str] = []
        cursor_y = ptop

        def _append_band_text(y_start: float, y_end: float) -> None:
            band_top = max(ptop, min(y_start, pbottom))
            band_bottom = max(ptop, min(y_end, pbottom))
            if band_bottom - band_top <= 0.5:
                return
            cropped = non_table_page.crop((px0, band_top, px1, band_bottom))
            band_text = (cropped.extract_text() or "").strip()
            if band_text:
                segments.append(band_text)

        for bbox, formatted_table in valid_tables:
            t_top = max(ptop, min(float(bbox[1]), pbottom))
            t_bottom = max(t_top, min(float(bbox[3]), pbottom))

            # 표 위쪽 일반 텍스트
            if t_top > cursor_y:
                _append_band_text(cursor_y, t_top)

            # 표와 같은 높이의 좌우 일반 텍스트가 있다면 누락 없이 포함
            side_top = max(cursor_y, t_top)
            if t_bottom > side_top:
                _append_band_text(side_top, t_bottom)

            segments.append(formatted_table)
            cursor_y = max(cursor_y, t_bottom)

        # 마지막 표 아래쪽 일반 텍스트
        if cursor_y < pbottom:
            _append_band_text(cursor_y, pbottom)

        return clean_page_text("\n\n".join(segments))
    except Exception:
        # 좌표 기반 크롭이 실패하는 특수 PDF는 extract_text + extract_tables 조합으로 안전하게 폴백
        parts: list[str] = []
        body_text = (page.extract_text() or "").strip()
        if body_text:
            parts.append(body_text)
        for raw_table in page.extract_tables() or []:
            formatted = format_table(raw_table)
            if formatted:
                parts.append(formatted)
        return clean_page_text("\n\n".join(parts))


def extract_pdf_pages_with_pypdf(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """pypdf를 사용해 페이지별(1부터 시작) 텍스트를 추출합니다."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        pages.append((page_num, clean_page_text(raw_text)))
    return pages


def extract_pdf_pages(pdf_bytes: bytes) -> tuple[list[tuple[int, str]], str]:
    """pdfplumber로 PDF를 추출하고 실패 시 pypdf로 폴백합니다."""
    if pdfplumber is None:
        return extract_pdf_pages_with_pypdf(pdf_bytes), "pypdf (pdfplumber 미설치)"

    try:
        pages: list[tuple[int, str]] = []
        fallback_reader: PdfReader | None = None
        fallback_pages = 0

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                try:
                    text = _extract_pdfplumber_page(page)
                except Exception:
                    if fallback_reader is None:
                        fallback_reader = PdfReader(io.BytesIO(pdf_bytes))
                    raw_text = (
                        fallback_reader.pages[page_num - 1].extract_text() or ""
                        if page_num - 1 < len(fallback_reader.pages)
                        else ""
                    )
                    text = clean_page_text(raw_text)
                    fallback_pages += 1
                pages.append((page_num, text))

        parser_label = (
            f"pdfplumber (일부 {fallback_pages}p pypdf 폴백)"
            if fallback_pages > 0
            else "pdfplumber"
        )
        return pages, parser_label
    except Exception as exc:
        print(f"    [WARN] pdfplumber 추출 실패({exc}) -> pypdf로 폴백합니다.")
        return extract_pdf_pages_with_pypdf(pdf_bytes), "pypdf (fallback)"


def decode_text_bytes(raw_bytes: bytes) -> str:
    """UTF-8 및 국내 문서에서 흔한 CP949/EUC-KR 인코딩을 순차적으로 디코딩합니다."""
    for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def extract_document_pages(
    filename: str,
    raw_bytes: bytes,
) -> tuple[list[tuple[int, str]], str]:
    """파일 확장자에 따라 페이지별(1부터 시작) 텍스트 목록을 반환합니다."""
    ext = PurePosixPath(filename).suffix.lower()
    if ext == ".pdf":
        return extract_pdf_pages(raw_bytes)
    if ext in {".txt", ".md"}:
        cleaned = clean_page_text(decode_text_bytes(raw_bytes))
        return [(1, cleaned)], f"text ({ext})"
    raise ValueError(f"지원하지 않는 파일 형식입니다: {filename}")


def split_page_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """페이지 텍스트를 chunk_size 단위, chunk_overlap 중첩으로 분할합니다."""
    normalized = text.strip()
    if not normalized:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap은 chunk_size보다 작아야 합니다.")

    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    text_len = len(normalized)
    start = 0

    while start < text_len:
        target_end = min(start + chunk_size, text_len)
        end = target_end

        # 문장·줄바꿈·단어 경계를 우선 탐색해 문맥 절단을 최소화
        if target_end < text_len:
            min_cut = max(start + chunk_overlap + 1, target_end - 120)
            window = normalized[min_cut:target_end]
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                sep_pos = window.rfind(sep)
                if sep_pos != -1:
                    end = min_cut + sep_pos + len(sep)
                    break

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)

        # 다음 시작점이 단어 중간에 걸리면 가까운 공백/줄바꿈 다음으로 살짝 정렬
        if next_start > 0 and not normalized[next_start - 1].isspace():
            search_limit = min(next_start + 30, end)
            match = re.search(r"\s+", normalized[next_start:search_limit])
            if match:
                candidate = next_start + match.end()
                if start < candidate < end:
                    next_start = candidate

        start = next_start

    return chunks


def build_page_chunks(
    filename: str,
    doc_idx: int,
    page_num: int,
    page_text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """페이지 텍스트를 청킹하고 문맥 유지 헤더와 안전한 ASCII 키를 부여합니다."""
    header = f"[문서: {filename} | {page_num}페이지]\n"
    raw_chunks = split_page_text(
        page_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    records: list[ChunkRecord] = []
    for chunk_idx, body in enumerate(raw_chunks):
        vector_key = f"doc{doc_idx:02d}_p{page_num:02d}_c{chunk_idx:03d}"
        records.append(
            ChunkRecord(
                key=vector_key,
                source=filename,
                page=page_num,
                chunk_index=chunk_idx,
                text=f"{header}{body}",
            )
        )
    return records


def list_supported_s3_keys(
    s3_client: Any,
    bucket: str,
    prefix: str = "",
) -> list[str]:
    """S3 버킷에서 .pdf, .txt, .md 대상 파일 키 목록을 정렬해 반환합니다."""
    paginator = s3_client.get_paginator("list_objects_v2")
    paginate_kwargs: dict[str, Any] = {"Bucket": bucket}
    if prefix:
        paginate_kwargs["Prefix"] = prefix

    keys: list[str] = []
    for page in paginator.paginate(**paginate_kwargs):
        for obj in page.get("Contents", []):
            key = obj.get("Key", "")
            if not key or key.endswith("/"):
                continue
            if PurePosixPath(key).suffix.lower() in SUPPORTED_EXTENSIONS:
                keys.append(key)

    return sorted(keys)


def generate_embedding(
    bedrock_client: Any,
    text: str,
    model_id: str = EMBEDDING_MODEL_ID,
    dimensions: int = EMBEDDING_DIMENSIONS,
    normalize: bool = EMBEDDING_NORMALIZE,
    max_retries: int = 5,
) -> list[float]:
    """Bedrock Titan Embed Text v2로 텍스트 임베딩(float32 호환 리스트)을 생성합니다."""
    payload = json.dumps(
        {
            "inputText": text,
            "dimensions": dimensions,
            "normalize": normalize,
        },
        ensure_ascii=False,
    )

    for attempt in range(1, max_retries + 1):
        try:
            response = bedrock_client.invoke_model(
                modelId=model_id,
                body=payload,
                contentType="application/json",
                accept="application/json",
            )
            body = json.loads(response["body"].read().decode("utf-8"))
            embedding = [float(v) for v in body["embedding"]]

            if len(embedding) != dimensions:
                raise ValueError(
                    f"임베딩 차원 불일치: 기대 {dimensions}, 실제 {len(embedding)}"
                )
            if not all(math.isfinite(v) for v in embedding):
                raise ValueError("임베딩 벡터에 유효하지 않은 값(NaN/Inf)이 포함되어 있습니다.")

            return embedding
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code in _RETRYABLE_ERROR_CODES and attempt < max_retries:
                wait_sec = min(2 ** (attempt - 1), 16)
                print(
                    f"    [RETRY] Bedrock 일시 오류({error_code}), "
                    f"{wait_sec}초 후 재시도 ({attempt}/{max_retries})"
                )
                time.sleep(wait_sec)
                continue
            raise

    raise RuntimeError("임베딩 생성에 실패했습니다.")


def put_vector_batch(
    s3vectors_client: Any,
    vector_bucket: str,
    index_name: str,
    batch: list[dict[str, Any]],
    max_retries: int = 5,
) -> int:
    """S3 Vectors 인덱스에 벡터 배치를 적재합니다."""
    if not batch:
        return 0

    for attempt in range(1, max_retries + 1):
        try:
            s3vectors_client.put_vectors(
                vectorBucketName=vector_bucket,
                indexName=index_name,
                vectors=batch,
            )
            return len(batch)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code in _RETRYABLE_ERROR_CODES and attempt < max_retries:
                wait_sec = min(2 ** (attempt - 1), 16)
                print(
                    f"    [RETRY] S3 Vectors 일시 오류({error_code}), "
                    f"{wait_sec}초 후 재시도 ({attempt}/{max_retries})"
                )
                time.sleep(wait_sec)
                continue
            raise

    raise RuntimeError("벡터 배치 적재에 실패했습니다.")


def extract_excerpt(chunk_text: str, max_len: int = EXCERPT_LENGTH) -> str:
    """검색 결과 출력용으로 헤더를 제외한 본문 발췌(최대 max_len자)를 생성합니다."""
    body = _CHUNK_HEADER_RE.sub("", chunk_text or "", count=1)
    compact = re.sub(r"\s+", " ", body).strip()
    if len(compact) <= max_len:
        return compact
    return compact[:max_len].rstrip() + "..."


def verify_vector_search(
    bedrock_client: Any,
    s3vectors_client: Any,
    vector_bucket: str,
    index_name: str,
    query: str = VERIFY_QUERY,
    top_k: int = VERIFY_TOP_K,
) -> list[dict[str, Any]]:
    """검증 질의로 임베딩을 생성하고 S3 Vectors 상위 k개 검색 결과를 조회합니다."""
    query_embedding = generate_embedding(bedrock_client, query)
    response = s3vectors_client.query_vectors(
        vectorBucketName=vector_bucket,
        indexName=index_name,
        queryVector={"float32": query_embedding},
        topK=top_k,
        returnMetadata=True,
        returnDistance=True,
    )
    return response.get("vectors", [])


def _display_width(text: str) -> int:
    """터미널 고정폭 출력 시 한글 등 전각 문자를 2칸으로 계산한 표시 너비를 반환합니다."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1 for ch in text)


def _pad_display(text: str, width: int, align: str = "left") -> str:
    """한글/영문 혼합 문자열을 터미널 표시 너비 기준으로 정렬합니다."""
    pad = max(0, width - _display_width(text))
    if align == "right":
        return (" " * pad) + text
    return text + (" " * pad)


def print_ingestion_summary(
    stats_list: list[DocumentStats],
    total_uploaded: int,
    elapsed_seconds: float,
) -> None:
    """파일별 페이지 수, 생성 청크 수, 총 적재 벡터 수를 표 형식으로 출력합니다."""
    total_pages = sum(item.total_pages for item in stats_list)
    total_chunks = sum(item.chunk_count for item in stats_list)

    print("\n" + "=" * 78)
    print("적재 요약 (Ingestion Summary)")
    print("=" * 78)
    print(
        f"{_pad_display('No', 3, 'right')} | "
        f"{_pad_display('페이지', 8, 'right')} | "
        f"{_pad_display('청크', 8, 'right')} | "
        f"{_pad_display('파서', 22, 'left')} | 파일명"
    )
    print("-" * 78)
    for item in stats_list:
        print(
            f"{_pad_display(str(item.doc_idx), 3, 'right')} | "
            f"{_pad_display(f'{item.total_pages}p', 8, 'right')} | "
            f"{_pad_display(f'{item.chunk_count}개', 8, 'right')} | "
            f"{_pad_display(item.parser, 22, 'left')} | {item.filename}"
        )
    print("-" * 78)
    print(f"처리 문서 수    : {len(stats_list)}개")
    print(f"총 페이지 수    : {total_pages}페이지")
    print(f"총 생성 청크 수 : {total_chunks}개")
    print(f"총 적재 벡터 수 : {total_uploaded}개")
    print(f"총 소요 시간    : {elapsed_seconds:.2f}초")
    print("=" * 78)


def print_verification_results(
    query: str,
    results: list[dict[str, Any]],
    top_k: int = VERIFY_TOP_K,
) -> None:
    """최종 검색 검증 결과를 보기 좋게 출력합니다."""
    print("\n" + "=" * 78)
    print(f'최종 검색 검증 결과 (Query: "{query}", Top-{top_k})')
    print("=" * 78)

    if not results:
        print("검색 결과가 없습니다.")
        print("=" * 78)
        return

    for rank, item in enumerate(results, start=1):
        metadata = item.get("metadata") or {}
        source = metadata.get("source", "(출처 없음)")
        page = metadata.get("page", "-")
        distance = item.get("distance")
        distance_str = f"{distance:.4f}" if isinstance(distance, (int, float)) else "N/A"
        excerpt = extract_excerpt(metadata.get("text", ""), max_len=EXCERPT_LENGTH)
        vector_key = item.get("key", "-")

        print(f"[Top {rank}] 출처: {source} | 페이지: {page}p | distance: {distance_str}")
        print(f"        key : {vector_key}")
        print(f"        발췌: {excerpt}")
        if rank < len(results):
            print("-" * 78)

    print("=" * 78)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="S3 문서를 청킹·임베딩하여 Amazon S3 Vectors에 적재합니다."
    )
    parser.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION", DEFAULT_REGION),
        help=f"AWS 리전 (기본값: {DEFAULT_REGION})",
    )
    parser.add_argument(
        "--docs-bucket",
        default=os.environ.get("DOCS_BUCKET", DEFAULT_DOCS_BUCKET),
        help=f"원본 문서 S3 버킷명 (기본값: {DEFAULT_DOCS_BUCKET})",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="S3 객체 탐색 접두사 (기본값: 전체)",
    )
    parser.add_argument(
        "--vector-bucket",
        default=os.environ.get("VECTOR_BUCKET", DEFAULT_VECTOR_BUCKET),
        help=f"S3 Vectors 버킷명 (기본값: {DEFAULT_VECTOR_BUCKET})",
    )
    parser.add_argument(
        "--index-name",
        default=os.environ.get("VECTOR_INDEX", DEFAULT_INDEX_NAME),
        help=f"S3 Vectors 인덱스명 (기본값: {DEFAULT_INDEX_NAME})",
    )
    parser.add_argument(
        "--query",
        default=VERIFY_QUERY,
        help=f'적재 후 검증 검색어 (기본값: "{VERIFY_QUERY}")',
    )
    return parser.parse_args()


def run_ingestion(
    region: str = DEFAULT_REGION,
    docs_bucket: str = DEFAULT_DOCS_BUCKET,
    prefix: str = "",
    vector_bucket: str = DEFAULT_VECTOR_BUCKET,
    index_name: str = DEFAULT_INDEX_NAME,
    verify_query: str = VERIFY_QUERY,
) -> tuple[list[DocumentStats], int, list[dict[str, Any]]]:
    """전체 RAG 데이터 적재 및 검색 검증 파이프라인을 실행합니다."""
    started_at = time.perf_counter()

    print("=" * 78)
    print("CNU 학사·장학 RAG 데이터 적재 시작")
    print("=" * 78)
    print(f"리전            : {region}")
    print(f"문서 S3 버킷    : {docs_bucket}" + (f" (prefix: {prefix})" if prefix else ""))
    print(f"벡터 버킷/인덱스: {vector_bucket} / {index_name}")
    print(
        f"임베딩 모델     : {EMBEDDING_MODEL_ID} "
        f"(dimensions={EMBEDDING_DIMENSIONS}, normalize={EMBEDDING_NORMALIZE})"
    )
    print(
        f"청킹 / 배치     : {CHUNK_SIZE}자 (중첩 {CHUNK_OVERLAP}자) / "
        f"{PUT_BATCH_SIZE}개 단위 적재"
    )
    print("=" * 78)

    s3_client = boto3.client("s3", region_name=region)
    bedrock_client = boto3.client("bedrock-runtime", region_name=region)
    s3vectors_client = boto3.client("s3vectors", region_name=region)

    print("\n[1/3] S3 문서 목록 조회 중...")
    s3_keys = list_supported_s3_keys(s3_client, docs_bucket, prefix=prefix)
    if not s3_keys:
        print(
            f"대상 파일(.pdf, .txt, .md)을 찾지 못했습니다. "
            f"버킷 '{docs_bucket}'을 확인해주세요."
        )
        return [], 0, []

    print(f"발견된 대상 문서: {len(s3_keys)}개")

    print("\n[2/3] 문서 텍스트 추출, 청킹, 임베딩 생성 및 S3 Vectors 배치 적재 중...")
    stats_list: list[DocumentStats] = []
    pending_vectors: list[dict[str, Any]] = []
    total_uploaded = 0
    batch_num = 0

    for doc_idx, s3_key in enumerate(s3_keys, start=1):
        filename = PurePosixPath(s3_key).name
        print(f"\n  [{doc_idx:02d}/{len(s3_keys):02d}] {filename}")

        s3_obj = s3_client.get_object(Bucket=docs_bucket, Key=s3_key)
        raw_bytes = s3_obj["Body"].read()

        pages, parser_name = extract_document_pages(filename, raw_bytes)
        total_pages = len(pages)
        extracted_pages = sum(1 for _, text in pages if text)

        doc_chunks: list[ChunkRecord] = []
        for page_num, page_text in pages:
            if not page_text:
                continue
            doc_chunks.extend(
                build_page_chunks(
                    filename=filename,
                    doc_idx=doc_idx,
                    page_num=page_num,
                    page_text=page_text,
                    chunk_size=CHUNK_SIZE,
                    chunk_overlap=CHUNK_OVERLAP,
                )
            )

        stats_list.append(
            DocumentStats(
                doc_idx=doc_idx,
                s3_key=s3_key,
                filename=filename,
                parser=parser_name,
                total_pages=total_pages,
                extracted_pages=extracted_pages,
                chunk_count=len(doc_chunks),
            )
        )

        print(
            f"    - 파서: {parser_name} | 페이지: {total_pages}p "
            f"(텍스트 추출 {extracted_pages}p) | 생성 청크: {len(doc_chunks)}개"
        )

        if not doc_chunks:
            print("    - [WARN] 추출된 텍스트가 없어 적재를 건너뜁니다.")
            continue

        for chunk in doc_chunks:
            embedding = generate_embedding(bedrock_client, chunk.text)
            pending_vectors.append(
                {
                    "key": chunk.key,
                    "data": {"float32": embedding},
                    "metadata": {
                        "source": chunk.source,
                        "page": str(chunk.page),
                        "chunk_index": str(chunk.chunk_index),
                        "text": chunk.text,
                    },
                }
            )

            if len(pending_vectors) >= PUT_BATCH_SIZE:
                batch_num += 1
                uploaded = put_vector_batch(
                    s3vectors_client=s3vectors_client,
                    vector_bucket=vector_bucket,
                    index_name=index_name,
                    batch=pending_vectors[:PUT_BATCH_SIZE],
                )
                total_uploaded += uploaded
                pending_vectors = pending_vectors[PUT_BATCH_SIZE:]
                print(
                    f"    - 배치 #{batch_num} 적재 완료: {uploaded}개 "
                    f"(누적 {total_uploaded}개)"
                )

    # 남은 잔여 벡터 배치 적재
    if pending_vectors:
        batch_num += 1
        uploaded = put_vector_batch(
            s3vectors_client=s3vectors_client,
            vector_bucket=vector_bucket,
            index_name=index_name,
            batch=list(pending_vectors),
        )
        total_uploaded += uploaded
        pending_vectors = []
        print(
            f"\n  - 최종 잔여 배치 #{batch_num} 적재 완료: {uploaded}개 "
            f"(누적 {total_uploaded}개)"
        )

    elapsed_seconds = time.perf_counter() - started_at
    print_ingestion_summary(stats_list, total_uploaded, elapsed_seconds)

    print(f'\n[3/3] 적재 검증 검색 실행 중 (Query: "{verify_query}")...')
    results = verify_vector_search(
        bedrock_client=bedrock_client,
        s3vectors_client=s3vectors_client,
        vector_bucket=vector_bucket,
        index_name=index_name,
        query=verify_query,
        top_k=VERIFY_TOP_K,
    )
    print_verification_results(verify_query, results)

    return stats_list, total_uploaded, results


def main() -> int:
    _configure_stdio()
    args = parse_args()

    try:
        run_ingestion(
            region=args.region,
            docs_bucket=args.docs_bucket,
            prefix=args.prefix,
            vector_bucket=args.vector_bucket,
            index_name=args.index_name,
            verify_query=args.query,
        )
        return 0
    except (BotoCoreError, ClientError) as exc:
        print(f"\n[ERROR] AWS 호출 중 오류가 발생했습니다: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[ERROR] 적재 실행 중 오류가 발생했습니다: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
