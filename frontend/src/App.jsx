import { useCallback, useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './App.css'

const RECOMMENDED_QUESTIONS = [
  {
    id: 'scholarship',
    category: '장학금·근로',
    question: '국가장학금 성적 기준이랑 국가근로장학금 시급 알려줘',
    isFallbackTest: false,
  },
  {
    id: 'leave-scholarship',
    category: '휴학·등록',
    question: '휴학 예정인데 장학생으로 뽑혔어. 등록금 안 내고 휴학해도 돼?',
    isFallbackTest: false,
  },
  {
    id: 'graduation-curriculum',
    category: '졸업·융합전공',
    question:
      '전파정보통신공학 2025~2026 교육과정 단수전공 졸업 학점이랑, 클라우드 융합전공 졸업종합시험 대체 자격증 알려줘',
    isFallbackTest: false,
  },
  {
    id: 'unanswerable-test',
    category: '답변 불가 테스트',
    question: '오늘 충남대 학생식당 학식 메뉴 뭐야?',
    isFallbackTest: true,
  },
]

const RAW_API_URL = import.meta.env.VITE_API_URL
const NORMALIZED_API_URL = RAW_API_URL ? RAW_API_URL.trim().replace(/\/+$/, '') : ''

function formatTime(date) {
  return date.toLocaleTimeString('ko-KR', {
    hour: '2-digit',
    minute: '2-digit',
  })
}

function formatSourceLabel(source) {
  const fileName = source?.file_name?.trim() || '알 수 없는 문서'
  const rawPage =
    source?.page !== undefined && source?.page !== null ? String(source.page).trim() : ''
  if (!rawPage) {
    return `[출처: ${fileName}]`
  }
  const pageLabel = rawPage.endsWith('페이지') ? rawPage : `${rawPage}페이지`
  return `[출처: ${fileName} - ${pageLabel}]`
}

function createMessageId(prefix) {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

async function fetchHealthStatus(signal) {
  try {
    const response = await fetch(`${NORMALIZED_API_URL}/health`, {
      method: 'GET',
      headers: {
        Accept: 'application/json',
      },
      signal,
    })

    const rawText = await response.text()
    let data = null
    if (rawText) {
      try {
        data = JSON.parse(rawText)
      } catch {
        data = null
      }
    }

    if (!response.ok || !data || data.status !== 'ok') {
      const detail =
        data?.error || data?.message || rawText || `HTTP ${response.status}`
      throw new Error(detail)
    }

    const docsCount =
      typeof data.uploaded_docs_count === 'number'
        ? data.uploaded_docs_count
        : Number(data.uploaded_docs_count) || 0

    return {
      status: 'ok',
      docsCount,
      error: '',
    }
  } catch (err) {
    if (err?.name === 'AbortError') {
      return null
    }
    const message =
      err instanceof TypeError
        ? '네트워크 또는 CORS 연결 오류'
        : err?.message || '백엔드 상태 확인 실패'
    return {
      status: 'error',
      docsCount: 0,
      error: message,
    }
  }
}

const MARKDOWN_COMPONENTS = {
  table({ children }) {
    return (
      <div className="md-table-wrap">
        <table>{children}</table>
      </div>
    )
  },
  a({ href, children }) {
    return (
      <a href={href} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    )
  },
}

function SourceAccordionCard({ source, index }) {
  const [expanded, setExpanded] = useState(false)
  const label = formatSourceLabel(source)
  const snippet = source?.snippet?.trim() || '발췌된 원문 내용이 없습니다.'
  const hasScore = typeof source?.score === 'number' && Number.isFinite(source.score)
  const scorePercent = hasScore ? Math.round(source.score * 100) : null
  const panelId = `source-snippet-${index}`

  return (
    <div className={`source-card ${expanded ? 'source-card-open' : ''}`}>
      <button
        type="button"
        className="source-card-trigger"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        aria-controls={panelId}
      >
        <span className="source-card-left">
          <svg
            className="source-doc-icon"
            viewBox="0 0 20 20"
            fill="none"
            aria-hidden="true"
          >
            <path
              d="M6 2.75h5.25L15.5 7v10.25A1.25 1.25 0 0 1 14.25 18.5h-8.5A1.25 1.25 0 0 1 4.5 17.25V4A1.25 1.25 0 0 1 5.75 2.75H6Z"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />
            <path
              d="M11 2.75V7.25h4.5M7.25 10.5h5.5M7.25 13.5h4"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <span className="source-card-label">{label}</span>
        </span>
        <span className="source-card-right">
          {scorePercent !== null && (
            <span className="source-score-tag">유사도 {scorePercent}%</span>
          )}
          <svg
            className={`source-chevron ${expanded ? 'source-chevron-open' : ''}`}
            viewBox="0 0 20 20"
            fill="none"
            aria-hidden="true"
          >
            <path
              d="M5.5 7.75 10 12.25l4.5-4.5"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </span>
      </button>

      {expanded && (
        <div id={panelId} className="source-card-body">
          <span className="source-snippet-label">원문 발췌</span>
          <p className="source-snippet-text">{snippet}</p>
        </div>
      )}
    </div>
  )
}

function ChatBubble({ message, onRetry, isSending }) {
  if (message.role === 'user') {
    return (
      <div className="message-row message-row-user">
        <div className="user-bubble-group">
          <div className="user-bubble">{message.content}</div>
          <span className="message-time message-time-user">{message.timestamp}</span>
        </div>
      </div>
    )
  }

  const hasSources =
    message.grounded === true &&
    Array.isArray(message.sources) &&
    message.sources.length > 0

  return (
    <div className="message-row message-row-ai">
      <div className="ai-avatar" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none">
          <path
            d="M12 3 2.75 7.75 12 12.5l9.25-4.75L12 3Z"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinejoin="round"
          />
          <path
            d="M6.25 10.25v5.1c0 1.45 2.57 2.9 5.75 2.9s5.75-1.45 5.75-2.9v-5.1"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </div>

      <article className={`ai-card ${message.isError ? 'ai-card-error' : ''}`}>
        <div className="ai-card-meta">
          <span className="ai-sender-name">충남대 학사·장학 AI</span>
          <span className="message-time">{message.timestamp}</span>
        </div>

        {message.isError ? (
          <div className="error-body">
            <p className="error-text">{message.content}</p>
            {message.retryQuestion && (
              <button
                type="button"
                className="retry-button"
                onClick={() => onRetry(message.retryQuestion)}
                disabled={isSending}
              >
                다시 시도
              </button>
            )}
          </div>
        ) : (
          <>
            <div className="markdown-body">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={MARKDOWN_COMPONENTS}
              >
                {message.content}
              </ReactMarkdown>
            </div>

            {hasSources && (
              <section className="sources-section" aria-label="참고 근거 문서">
                <div className="sources-header">
                  <span className="sources-title">참고 근거 문서</span>
                  <span className="sources-count">{message.sources.length}건</span>
                </div>
                <div className="sources-list">
                  {message.sources.map((source, idx) => (
                    <SourceAccordionCard
                      key={`${message.id}-src-${source.file_name || 'doc'}-${source.page || idx}-${idx}`}
                      source={source}
                      index={`${message.id}-${idx}`}
                    />
                  ))}
                </div>
              </section>
            )}

            {message.grounded === false && (
              <div className="ungrounded-badge" role="note">
                <svg
                  className="ungrounded-icon"
                  viewBox="0 0 20 20"
                  fill="none"
                  aria-hidden="true"
                >
                  <circle
                    cx="10"
                    cy="10"
                    r="7.75"
                    stroke="currentColor"
                    strokeWidth="1.6"
                  />
                  <path
                    d="M10 6.25v4.25M10 13.5h.01"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                  />
                </svg>
                <span>근거 문서 없음 · 행정 부서 문의 안내</span>
              </div>
            )}
          </>
        )}
      </article>
    </div>
  )
}

function App() {
  const [health, setHealth] = useState(() =>
    NORMALIZED_API_URL
      ? { status: 'loading', docsCount: 0, error: '' }
      : {
          status: 'error',
          docsCount: 0,
          error: 'VITE_API_URL 환경변수가 설정되지 않았습니다.',
        },
  )
  const [messages, setMessages] = useState([])
  const [inputValue, setInputValue] = useState('')
  const [isSending, setIsSending] = useState(false)

  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)
  const chatAbortRef = useRef(null)
  const healthAbortRef = useRef(null)

  const handleRetryHealth = useCallback(async () => {
    if (healthAbortRef.current) {
      healthAbortRef.current.abort()
    }

    if (!NORMALIZED_API_URL) {
      setHealth({
        status: 'error',
        docsCount: 0,
        error: 'VITE_API_URL 환경변수가 설정되지 않았습니다.',
      })
      return
    }

    const controller = new AbortController()
    healthAbortRef.current = controller
    setHealth((prev) => ({ ...prev, status: 'loading', error: '' }))

    const result = await fetchHealthStatus(controller.signal)
    if (result) {
      setHealth(result)
    }
  }, [])

  useEffect(() => {
    if (!NORMALIZED_API_URL) {
      return () => {
        chatAbortRef.current?.abort()
      }
    }

    const controller = new AbortController()
    healthAbortRef.current = controller

    fetchHealthStatus(controller.signal).then((result) => {
      if (result) {
        setHealth(result)
      }
    })

    return () => {
      controller.abort()
      chatAbortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, isSending])

  const sendQuestion = useCallback(
    async (rawQuestion) => {
      const question = rawQuestion.trim()
      if (!question || isSending) {
        return
      }

      const userMessage = {
        id: createMessageId('user'),
        role: 'user',
        content: question,
        timestamp: formatTime(new Date()),
      }

      setMessages((prev) => [...prev, userMessage])
      setInputValue('')

      if (!NORMALIZED_API_URL) {
        setMessages((prev) => [
          ...prev,
          {
            id: createMessageId('ai-err'),
            role: 'assistant',
            isError: true,
            content:
              'VITE_API_URL 환경변수가 설정되지 않았습니다. frontend/.env 파일의 API 주소를 확인해 주세요.',
            retryQuestion: question,
            timestamp: formatTime(new Date()),
          },
        ])
        return
      }

      const controller = new AbortController()
      chatAbortRef.current = controller
      setIsSending(true)

      try {
        const response = await fetch(`${NORMALIZED_API_URL}/chat`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Accept: 'application/json',
          },
          body: JSON.stringify({ question }),
          signal: controller.signal,
        })

        const rawText = await response.text()
        let data = null
        if (rawText) {
          try {
            data = JSON.parse(rawText)
          } catch {
            data = null
          }
        }

        if (!response.ok) {
          const detail =
            data?.error ||
            data?.detail ||
            data?.message ||
            rawText ||
            `HTTP ${response.status}`
          throw new Error(`서버 응답 오류 (${response.status}): ${detail}`)
        }

        if (!data || typeof data !== 'object' || typeof data.answer !== 'string') {
          throw new Error('백엔드에서 올바른 답변 형식(JSON)을 반환하지 않았습니다.')
        }

        const aiMessage = {
          id: createMessageId('ai'),
          role: 'assistant',
          content: data.answer,
          grounded: Boolean(data.grounded),
          sources: Array.isArray(data.sources) ? data.sources : [],
          isError: false,
          timestamp: formatTime(new Date()),
        }

        setMessages((prev) => [...prev, aiMessage])
      } catch (err) {
        if (err?.name === 'AbortError') {
          return
        }

        const errorText =
          err instanceof TypeError
            ? '네트워크 또는 CORS 오류가 발생했습니다. AWS API Gateway 연결 상태와 잠시 후 다시 시도해 주세요.'
            : err?.message || '답변 생성 중 알 수 없는 오류가 발생했습니다.'

        setMessages((prev) => [
          ...prev,
          {
            id: createMessageId('ai-err'),
            role: 'assistant',
            isError: true,
            content: errorText,
            retryQuestion: question,
            timestamp: formatTime(new Date()),
          },
        ])
      } finally {
        if (chatAbortRef.current === controller) {
          chatAbortRef.current = null
          setIsSending(false)
        }
      }
    },
    [isSending],
  )

  const handleSubmit = (event) => {
    event.preventDefault()
    sendQuestion(inputValue)
  }

  const handleInputKeyDown = (event) => {
    if (event.key === 'Enter' && (event.nativeEvent.isComposing || event.keyCode === 229)) {
      event.preventDefault()
    }
  }

  const handleResetChat = () => {
    if (chatAbortRef.current) {
      chatAbortRef.current.abort()
      chatAbortRef.current = null
    }
    setIsSending(false)
    setMessages([])
    setInputValue('')
    inputRef.current?.focus()
  }

  const hasConversation = messages.length > 0 || isSending

  return (
    <div className="app-viewport">
      <div className="chat-shell">
        <header className="chat-header">
          <div className="header-brand">
            <div className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 28 28" fill="none">
                <path
                  d="M14 4.25 3.5 9.5 14 14.75 24.5 9.5 14 4.25Z"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinejoin="round"
                />
                <path
                  d="M7.5 12.2v6.1c0 1.75 2.9 3.45 6.5 3.45s6.5-1.7 6.5-3.45v-6.1"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path
                  d="M23 10.5v6.25"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <div className="brand-copy">
              <h1 className="header-title">충남대학교 학사·장학 안내 AI 챗봇</h1>
              <p className="header-subtitle">
                충남대 학칙·장학·졸업 공식 문서 기반 RAG 챗봇
              </p>
            </div>
          </div>

          <div className="header-status-wrap">
            {health.status === 'ok' && (
              <div className="status-badge status-badge-ok" role="status">
                <span className="status-dot status-dot-ok" aria-hidden="true" />
                <span>AWS 연동 정상 · 등록 문서 {health.docsCount}개</span>
              </div>
            )}

            {health.status === 'loading' && (
              <div className="status-badge status-badge-loading" role="status">
                <span className="mini-spinner" aria-hidden="true" />
                <span>AWS 연동 확인 중...</span>
              </div>
            )}

            {health.status === 'error' && (
              <button
                type="button"
                className="status-badge status-badge-error"
                onClick={handleRetryHealth}
                title={`클릭하여 재확인 (${health.error})`}
              >
                <span className="status-dot status-dot-error" aria-hidden="true" />
                <span>AWS 연결 오류 · 재시도</span>
              </button>
            )}
          </div>
        </header>

        {hasConversation && (
          <nav className="top-chips-bar" aria-label="추천 예시 질문 빠른 선택">
            <span className="top-chips-label">추천 질문</span>
            <div className="top-chips-scroll">
              {RECOMMENDED_QUESTIONS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`quick-chip ${item.isFallbackTest ? 'quick-chip-test' : ''}`}
                  onClick={() => sendQuestion(item.question)}
                  disabled={isSending}
                  title={item.question}
                >
                  <span className="quick-chip-tag">{item.category}</span>
                  <span className="quick-chip-text">{item.question}</span>
                </button>
              ))}
            </div>
          </nav>
        )}

        <main className="chat-main" aria-live="polite">
          {!hasConversation ? (
            <section className="welcome-section" aria-label="시작 안내 및 추천 질문">
              <div className="welcome-card">
                <span className="welcome-pill">CNU Academic &amp; Scholarship RAG</span>
                <h2 className="welcome-heading">무엇을 도와드릴까요?</h2>
                <p className="welcome-desc">
                  충남대학교 공식 학칙·장학·교육과정 문서를 검색하여 출처와 함께 정확하게
                  안내해 드립니다. 아래 추천 질문을 클릭하거나 궁금한 내용을 입력해 보세요.
                </p>

                <div className="welcome-chips-header">
                  <span className="welcome-chips-title">추천 예시 질문</span>
                  <span className="welcome-chips-hint">클릭하면 바로 질문이 전송됩니다</span>
                </div>

                <div className="welcome-chips-grid">
                  {RECOMMENDED_QUESTIONS.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className={`welcome-chip-card ${
                        item.isFallbackTest ? 'welcome-chip-card-test' : ''
                      }`}
                      onClick={() => sendQuestion(item.question)}
                      disabled={isSending}
                    >
                      <div className="welcome-chip-top">
                        <span
                          className={`welcome-chip-badge ${
                            item.isFallbackTest ? 'welcome-chip-badge-test' : ''
                          }`}
                        >
                          {item.category}
                        </span>
                        <svg
                          className="welcome-chip-arrow"
                          viewBox="0 0 20 20"
                          fill="none"
                          aria-hidden="true"
                        >
                          <path
                            d="M5 10h10M11 6l4 4-4 4"
                            stroke="currentColor"
                            strokeWidth="1.7"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                          />
                        </svg>
                      </div>
                      <span className="welcome-chip-question">{item.question}</span>
                    </button>
                  ))}
                </div>
              </div>
            </section>
          ) : (
            <div className="messages-container">
              {messages.map((message) => (
                <ChatBubble
                  key={message.id}
                  message={message}
                  onRetry={sendQuestion}
                  isSending={isSending}
                />
              ))}

              {isSending && (
                <div className="message-row message-row-ai" role="status" aria-live="polite">
                  <div className="ai-avatar ai-avatar-pulse" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none">
                      <path
                        d="M12 3 2.75 7.75 12 12.5l9.25-4.75L12 3Z"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        strokeLinejoin="round"
                      />
                      <path
                        d="M6.25 10.25v5.1c0 1.45 2.57 2.9 5.75 2.9s5.75-1.45 5.75-2.9v-5.1"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </div>
                  <div className="ai-card ai-loading-card">
                    <div className="loading-dots" aria-hidden="true">
                      <span />
                      <span />
                      <span />
                    </div>
                    <p className="loading-text">
                      관련 학사 문서를 검색하고 근거 기반 답변을 생성하고 있습니다...
                    </p>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </main>

        <footer className="chat-footer">
          <form className="chat-form" onSubmit={handleSubmit}>
            <button
              type="button"
              className="reset-button"
              onClick={handleResetChat}
              disabled={!hasConversation}
              aria-label="대화 초기화"
              title="대화 내역 초기화"
            >
              <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
                <path
                  d="M4.5 10a5.5 5.5 0 1 0 1.45-3.73L4.5 7.75"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path
                  d="M4.5 4.25v3.5H8"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span className="reset-button-label">대화 초기화</span>
            </button>

            <input
              ref={inputRef}
              type="text"
              className="chat-input"
              value={inputValue}
              onChange={(event) => setInputValue(event.target.value)}
              onKeyDown={handleInputKeyDown}
              placeholder="장학금, 휴학, 졸업 요건 등 궁금한 학사 규정을 입력해 주세요..."
              aria-label="질문 입력"
              autoComplete="off"
            />

            <button
              type="submit"
              className="send-button"
              disabled={isSending || !inputValue.trim()}
            >
              <span>전송</span>
              <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
                <path
                  d="M3.5 10.25 16.5 4l-3.75 12.25-2.75-4.25-6.5-1.75Z"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinejoin="round"
                />
                <path
                  d="M16.5 4 10 12"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                />
              </svg>
            </button>
          </form>
          <p className="footer-notice">
            본 챗봇은 등록된 충남대학교 공식 문서를 기반으로 답변하며, 세부 행정 절차는 소속 학과
            또는 담당 부서에 최종 확인해 주세요.
          </p>
        </footer>
      </div>
    </div>
  )
}

export default App
