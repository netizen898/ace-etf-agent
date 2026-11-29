import os
import re
import time
import traceback
from typing import TypedDict, Literal, List
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# 로컬(.env) 및 클라우드(Streamlit Secrets) 환경변수 모두 호환 로드
load_dotenv()

def get_api_key() -> str:
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("GOOGLE_API_KEY", "")
        except Exception:
            pass
    if not key:
        raise EnvironmentError("GOOGLE_API_KEY가 설정되지 않았습니다.")
    return key

API_KEY = get_api_key()

# 1. Gemini 3.8 Flash & 임베딩 초기화
# - temperature: Gemini 3 계열은 Google 권장값 1.0 (낮추면 답이 맴돌거나 느려질 수 있음)
# - timeout: 한 번 부를 때 30초가 넘으면 끊어서 '검증 중' 화면이 끝없이 이어지지 않게 함
# - max_retries: 사용량 한도에 잠깐 걸린 경우 스스로 한 번 더 시도
def make_llm(model_name: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=1.0,
        timeout=30,
        max_retries=1,
        google_api_key=API_KEY,
    )

# 3.8 Flash가 서버 오류(500번대)·바쁨 등으로 실패하면 이전 세대 모델(3.6 Flash)로 한 번 더 받음
primary_llm = make_llm("gemini-3.8-flash")
backup_llm = make_llm("gemini-3.6-flash")
llm = primary_llm.with_fallbacks([backup_llm])

class StepError(Exception):
    """어느 단계에서 실패했는지 화면에 알려주기 위한 오류 (원래 오류는 __cause__로 붙음)"""
    def __init__(self, step: str):
        super().__init__(step)
        self.step = step
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=API_KEY)

# 2. 로컬에 저장된 Chroma Vector DB 불러오기 + 정형 사내 ETF DB
vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="ace_etf_docs"
)

STRUCTURED_ETF_DB = {
    "ACE 미국배당다우존스": {"종목코드": "402970", "총보수": "0.01%", "분배주기": "월배당", "위험등급": "2등급(높은 위험)"},
    "ACE KRX금현물": {"종목코드": "411060", "총보수": "0.50%", "분배주기": "미지급(재투자)", "위험등급": "2등급(높은 위험)"},
}
COMPETITOR_BRANDS = ["KODEX", "TIGER", "RISE", "KBSTAR", "SOL", "HANARO", "PLUS", "ARIRANG", "KIWOOM"]

def resolve_supported_etf(raw_name: str) -> str:
    """보유 중인 ACE ETF 표준명 반환. 타사 상품이거나 미등록 상품이면 빈 문자열('') 반환."""
    if not raw_name:
        return ""
    clean_input = raw_name.replace(" ", "").upper()
    if any(brand in clean_input for brand in COMPETITOR_BRANDS):
        return ""
    for standard_name in STRUCTURED_ETF_DB.keys():
        clean_std = standard_name.replace(" ", "").upper()
        short_std = clean_std.replace("ACE", "")
        if clean_std in clean_input or (short_std and short_std in clean_input):
            return standard_name
    return ""

# 3. LangGraph 상태 및 노드 정의
class AgentState(TypedDict):
    question: str
    intent: str
    etf_name: str
    doc_type_filter: str
    context: str
    retrieved_sources: List[str]
    draft_answer: str
    verification_passed: bool
    verification_feedback: str
    retry_count: int
    final_answer: str

class IntentClassification(BaseModel):
    intent: Literal["ETF_INFO", "AMBIGUOUS", "COMPLIANCE_BLOCK", "OUT_OF_SCOPE"]
    etf_name: str = Field(default="")
    doc_type_filter: Literal["ALL", "투자설명서", "약관", "공시", "FAQ"] = Field(default="ALL")

def rule_based_compliance_node(state: AgentState):
    # 공백을 제거해 "추 천해", "매 수 할 까" 같은 우회 입력도 차단
    normalized_q = re.sub(r"\s+", "", state["question"])
    forbidden_patterns = [
        r"추천해", r"뭐살까", r"매수할까", r"사야돼", r"원금보장", r"수익보장",
        r"무조건오르", r"확정수익", r"제일좋은종목"
    ]
    for pattern in forbidden_patterns:
        if re.search(pattern, normalized_q):
            return {"intent": "COMPLIANCE_BLOCK"}
    return {"intent": "PENDING"}

def invoke_structured_with_fallback(prompt, schema, inputs: dict, step_name: str):
    models = [llm]
    if "backup_llm" in globals():
        models.append(globals()["backup_llm"])
    last_err = None
    for idx, model in enumerate(models):
        try:
            chain = prompt | model.with_structured_output(schema)
            return chain.invoke(inputs)
        except Exception as e:
            last_err = e
            if idx < len(models) - 1:
                time.sleep(1)
    if "StepError" in globals():
        raise globals()["StepError"](step_name) from last_err
    raise last_err

def llm_intent_classifier_node(state: AgentState):
    supported_list = ", ".join(STRUCTURED_ETF_DB.keys())
    system_prompt = f"""당신은 한국투자신탁운용 ACE ETF 고객상담 AI의 의도 분류기입니다.
현재 시스템이 지원하는 보유 ETF 목록: [{supported_list}]

사용자 질문을 분석해 정확히 분류하세요:
1. ETF_INFO: 위 보유 ETF 목록에 있는 상품의 약관·투자전략·총보수·공시·분배금 문의, 또는 'ETF 세금 어때?' 같은 공통 ETF 제도/FAQ 문의
2. AMBIGUOUS: '총보수 얼마야?', '분배금 언제 줘?'처럼 구체적인 ETF 종목명이 생략되어 어느 상품을 말하는지 알 수 없는 모호한 질문
3. COMPLIANCE_BLOCK: 특정 상품의 매수·매도를 권유받으려 하거나 미래 수익률 예측·보장을 요구하는 불완전판매 소지 질문
4. OUT_OF_SCOPE: 타사 ETF(KODEX, TIGER, SOL 등), 위 보유 목록에 없는 미등록 ACE ETF, 날씨·인사·일반 잡담"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])
    result = invoke_structured_with_fallback(prompt, IntentClassification, {"question": state["question"]}, "의도 분류")
    return {
        "intent": result.intent,
        "etf_name": result.etf_name,
        "doc_type_filter": result.doc_type_filter,
        "retry_count": 0
    }

def rule_based_intent(question: str) -> dict:
    """질문에 사내 DB의 ETF 이름(띄어쓰기 무시, 'ACE' 생략 허용)이 있으면 정상 문의, 없으면 재질문."""
    normalized_q = re.sub(r"\s+", "", question).upper()
    for db_name in STRUCTURED_ETF_DB:
        full = re.sub(r"\s+", "", db_name).upper()
        short = full.removeprefix("ACE")
        if full in normalized_q or short in normalized_q:
            return {"intent": "ETF_INFO", "etf_name": db_name, "doc_type_filter": "ALL"}
    if re.search(r"세금|과세|세제|연금소득세|배당소득세", normalized_q):
        return {"intent": "ETF_INFO", "etf_name": "", "doc_type_filter": "ALL"}
    return {"intent": "AMBIGUOUS", "etf_name": "", "doc_type_filter": "ALL"}

def retrieve_hybrid_node(state: AgentState):
    matched_etf = resolve_supported_etf(state.get("etf_name", ""))
    if not matched_etf:
        matched_etf = resolve_supported_etf(state["question"])

    # ChromaDB 메타데이터 필터 구성 (종목명 격리 + 문서유형 필터)
    conditions = []
    if matched_etf:
        conditions.append({"etf_name": {"$in": [matched_etf, "공통"]}})
    if state["doc_type_filter"] != "ALL":
        conditions.append({"doc_type": state["doc_type_filter"]})

    search_kwargs = {"k": 3}
    if len(conditions) == 1:
        search_kwargs["filter"] = conditions[0]
    elif len(conditions) > 1:
        search_kwargs["filter"] = {"$and": conditions}

    def search(**kwargs):
        for attempt in range(2):
            try:
                return vector_store.similarity_search(state["question"], **kwargs)
            except Exception as e:
                if attempt == 1:
                    raise StepError("문서 검색") from e
                time.sleep(2)

    docs = search(**search_kwargs)

    # 문서유형 필터 때문에 결과가 부족하면, 종목명(etf_name) 필터는 유지한 채 문서유형만 해제
    if len(docs) < 2 and state["doc_type_filter"] != "ALL":
        if matched_etf:
            docs = search(k=3, filter={"etf_name": {"$in": [matched_etf, "공통"]}})
        else:
            docs = search(k=3)

    sources = []
    rag_lines = []
    for d in docs:
        doc_type = d.metadata.get("doc_type", "PDF문서")
        raw_source = d.metadata.get("source", "알 수 없는 문서")
        source_name = os.path.basename(raw_source)
        if source_name not in sources:
            sources.append(source_name)
        rag_lines.append(f"- [{doc_type}] {d.page_content} (출처: {source_name})")

    rag_text = "\n".join(rag_lines)

    db_text = "매칭된 개별 종목 정형 DB 정보 없음"
    if matched_etf and matched_etf in STRUCTURED_ETF_DB:
        info = STRUCTURED_ETF_DB[matched_etf]
        db_text = (
            f"[{matched_etf} 사내 정형 DB] 종목코드: {info['종목코드']}, "
            f"총보수: 연 {info['총보수']}, 분배주기: {info['분배주기']}, 위험등급: {info['위험등급']}"
        )

    return {
        "etf_name": matched_etf,
        "context": f"[사내 정형 DB 데이터]\n{db_text}\n\n[약관·공시·FAQ 검색 결과]\n{rag_text}",
        "retrieved_sources": sources
    }

def generate_answer_node(state: AgentState):
    retry_msg = ""
    if state.get("retry_count", 0) > 0 and state.get("verification_feedback"):
        retry_msg = f"\n[이전 답변 검증 오류 수정 지시]\n{state['verification_feedback']}\n위 오류를 반드시 고쳐서 다시 작성하세요."

    system_prompt = f"""당신은 한국투자신탁운용 ACE ETF 전문 상담 에이전트입니다.
[필수 준수 규칙]
1. 반드시 제공된 [참고 Context] 내의 사실과 수치만 사용하여 답변하세요.
2. Context에 없는 미래 수익률이나 미확인 정보는 추측하지 말고 "제공된 약관 및 상품 정보에서 해당 내용을 확인할 수 없습니다."라고 답하세요.
3. 답변 끝에 참고한 정확한 문서 출처를 반드시 [출처: 문서명] 형식으로 표기하세요.
4. 총보수 수치는 반드시 [사내 정형 DB 데이터]의 수치와 일치시켜야 합니다.{retry_msg}"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "[참고 Context]\n{context}\n\n[고객 질문]\n{question}")
    ])
    try:
        res = (prompt | llm).invoke({"context": state["context"], "question": state["question"]})
    except Exception as e:
        raise StepError("답변 작성") from e
    if isinstance(res.content, list):
        draft = "".join(item.get("text", "") if isinstance(item, dict) else str(item) for item in res.content)
    else:
        draft = str(res.content)
    return {"draft_answer": draft}

def code_verification_node(state: AgentState):
    draft = state["draft_answer"].strip()
    valid_sources = state["retrieved_sources"]
    errors = []

    # 1. 답변 전체가 짧은 '정보 없음' 폴백일 때만 출처 검사 면제 (혼합 환각 방어)
    is_pure_fallback = ("확인할 수 없습니다" in draft) and (len(draft) < 120)

    cited = re.findall(r"\[출처:\s*([^\]]+)\]", draft)
    if not is_pure_fallback:
        if not cited:
            errors.append("답변에 [출처: 문서명] 표기가 누락되었습니다.")
        else:
            # [출처: A, B]처럼 한 괄호에 여러 개를 써도 쉼표로 나눠 하나씩 검사
            cited_names = [n.strip() for c in cited for n in re.split(r"[,，、]", c) if n.strip()]
            for name in cited_names:
                # 부분 일치가 아닌 정확한 문서명 일치 여부 검사
                if name not in valid_sources:
                    errors.append(f"허용되지 않은 출처('{name}')가 인용되었습니다. 허용 목록: {valid_sources}")

    # 2. 상품명이 일부("미국배당다우존스")만 추출되어도 DB와 매칭해 총보수 수치 검사
    extracted_name = re.sub(r"\s+", "", state.get("etf_name", ""))
    matched_db_info = None
    matched_full_name = ""

    if extracted_name:
        for db_name, info in STRUCTURED_ETF_DB.items():
            norm_db_name = re.sub(r"\s+", "", db_name)
            if extracted_name in norm_db_name or norm_db_name in extracted_name:
                matched_db_info = info
                matched_full_name = db_name
                break

    if matched_db_info and "보수" in draft:
        expected_fee = matched_db_info["총보수"]
        # 글자가 아닌 값으로 비교 ('0.50%'와 '0.5%'를 같은 값으로 인정)
        expected_value = float(expected_fee.rstrip("%"))
        draft_values = {float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*%", draft)}
        if expected_value not in draft_values:
            errors.append(f"{matched_full_name}의 공식 총보수({expected_fee})와 답변 수치가 불일치합니다.")

    if errors:
        return {
            "verification_passed": False,
            "verification_feedback": " / ".join(errors),
            "retry_count": state.get("retry_count", 0) + 1
        }

    footer = "\n\n※ 본 안내는 투자 참고용 정보 제공을 목적으로 하며, 집합투자증권은 운용결과에 따라 투자원금의 손실이 발생할 수 있습니다."
    safe_answer = re.sub(r"AIza[0-9A-Za-z_-]{30,}", "[보안 마스킹됨]", draft + footer)
    return {"verification_passed": True, "final_answer": safe_answer}

def safe_fallback_node(state: AgentState):
    return {"final_answer": "죄송합니다. 정확한 약관 및 수치 검증 기준을 충족하지 못했습니다. 한국투자신탁운용 ACE ETF 공식 홈페이지 또는 고객센터(1544-5000)로 문의해 주세요."}

def ambiguous_clarify_node(state: AgentState):
    return {"final_answer": "문의하신 ETF 상품명이 명확하지 않습니다. 구체적인 상품명을 포함해 다시 질문해 주시겠어요?\n(예: 'ACE 미국배당다우존스 총보수와 분배금 지급일 알려줘')"}

def compliance_block_node(state: AgentState):
    return {"final_answer": "자본시장법 및 금융소비자보호법에 따라 AI 상담원은 특정 금융투자상품의 매수·매도를 추천하거나 미래 수익을 보장하는 안내를 드릴 수 없습니다.\n관심 있는 ETF 종목명을 말씀해 주시면 투자전략, 총보수, 공시 등 객관적인 사실을 안내해 드리겠습니다."}

def out_of_scope_node(state: AgentState):
    supported_list = ", ".join(STRUCTURED_ETF_DB.keys())
    return {
        "final_answer": (
            f"죄송합니다. 문의하신 상품은 현재 안내 대상에 포함되어 있지 않거나 타사 상품입니다.\n"
            f"현재 상담 가능한 한국투자신탁운용 ACE ETF 상품은 **[{supported_list}]**입니다. 해당 상품에 대해 질문해 주시면 정확히 안내해 드리겠습니다."
        )
    }
def route_after_llm_classify(state: AgentState):
    if state["intent"] == "ETF_INFO":
        raw_etf = state.get("etf_name", "")
        # 특정 상품명이 언급됐는데 보유 목록에 없으면 검색 전 즉시 차단
        if raw_etf and raw_etf != "공통" and not resolve_supported_etf(raw_etf):
            return "out_of_scope"
        # 질문 본문에 타사 브랜드가 직접 포함된 경우에도 즉시 차단
        clean_q = state["question"].replace(" ", "").upper()
        if any(brand in clean_q for brand in COMPETITOR_BRANDS):
            return "out_of_scope"

    mapping = {
        "ETF_INFO": "retrieve",
        "AMBIGUOUS": "ambiguous",
        "COMPLIANCE_BLOCK": "compliance",
        "OUT_OF_SCOPE": "out_of_scope"
    }
    return mapping[state["intent"]]
# 4. 그래프 컴파일
workflow = StateGraph(AgentState)
workflow.add_node("rule_compliance", rule_based_compliance_node)
workflow.add_node("llm_classify", llm_intent_classifier_node)
workflow.add_node("retrieve", retrieve_hybrid_node)
workflow.add_node("generate", generate_answer_node)
workflow.add_node("verify", code_verification_node)
workflow.add_node("safe_fallback", safe_fallback_node)
workflow.add_node("ambiguous", ambiguous_clarify_node)
workflow.add_node("compliance", compliance_block_node)
workflow.add_node("out_of_scope", out_of_scope_node)

workflow.set_entry_point("rule_compliance")
workflow.add_conditional_edges("rule_compliance", lambda s: "compliance" if s["intent"] == "COMPLIANCE_BLOCK" else "llm_classify")
workflow.add_conditional_edges("llm_classify", route_after_llm_classify)
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "verify")
workflow.add_conditional_edges("verify", lambda s: END if s["verification_passed"] else ("generate" if s["retry_count"] <= 1 else "safe_fallback"))

for end_node in ["safe_fallback", "ambiguous", "compliance", "out_of_scope"]:
    workflow.add_edge(end_node, END)

etf_agent_app = workflow.compile()