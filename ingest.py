import os
import shutil
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from google.api_core.exceptions import ResourceExhausted

# 1. 환경변수 로드
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY가 설정되지 않았습니다. .env 파일을 확인해주세요.")

def extract_metadata_from_filename(filename: str) -> dict:
    """PDF 파일명(공백 유무 무관)에서 표준 종목명(etf_name)과 문서유형(doc_type)을 자동 추출"""
    clean_name = filename.replace(" ", "").upper()

    # 종목명 매핑 (신규 PDF 추가 시 여기에 키워드만 추가)
    if "미국배당다우존스" in clean_name:
        etf_name = "ACE 미국배당다우존스"
    elif "KRX금현물" in clean_name or "금현물" in clean_name:
        etf_name = "ACE KRX금현물"
    else:
        etf_name = "공통"

    # 문서 유형 매핑
    if "약관" in clean_name:
        doc_type = "약관"
    elif "공시" in clean_name:
        doc_type = "공시"
    elif "FAQ" in clean_name:
        doc_type = "FAQ"
    else:
        doc_type = "투자설명서"

    return {"etf_name": etf_name, "doc_type": doc_type}

def main():
    print("1. 'data' 폴더에서 PDF 문서를 읽어옵니다...")
    loader = PyPDFDirectoryLoader("data")
    docs = loader.load()

    if not docs:
        print("오류: 'data' 폴더에 PDF 파일이 없거나 읽을 수 없습니다.")
        return

    # 각 페이지에 종목명(etf_name) 및 문서유형(doc_type) 메타데이터 주입
    for doc in docs:
        filename = os.path.basename(doc.metadata.get("source", ""))
        meta = extract_metadata_from_filename(filename)
        doc.metadata["etf_name"] = meta["etf_name"]
        doc.metadata["doc_type"] = meta["doc_type"]

    print(f"총 {len(docs)}페이지의 문서를 불러왔으며 메타데이터 태깅을 완료했습니다.")

    print("2. 문서를 적절한 크기(Chunk)로 분할합니다...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    splits = text_splitter.split_documents(docs)
    print(f"총 {len(splits)}개의 조각으로 분할되었습니다.")

    # 기존 DB가 있으면 삭제 후 깨끗하게 재구축 (중복 적재 방지)
    persist_dir = "./chroma_db"
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        print("기존 'chroma_db' 폴더를 초기화했습니다.")

print("3. 구글 임베딩 모델로 변환하여 임시 DB에 우선 저장합니다...")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=API_KEY
    )

    # 기존 DB를 바로 지우지 않고 임시 폴더(_temp)에 먼저 구축
    temp_persist_dir = "./chroma_db_temp"
    if os.path.exists(temp_persist_dir):
        shutil.rmtree(temp_persist_dir)

    batch_size = 10
    for i in range(0, len(splits), batch_size):
        batch = splits[i : i + batch_size]
        print(f"  - 진행 상황: {i+1} ~ {min(i+batch_size, len(splits))} 번째 조각 저장 중...")

        success = False
        retry_count = 0
        max_retries = 3  # 무한 루프 방지를 위한 최대 재시도 횟수 설정

        while not success and retry_count < max_retries:
            try:
                if i == 0:
                    vector_store = Chroma.from_documents(
                        documents=batch,
                        embedding=embeddings,
                        persist_directory=temp_persist_dir,
                        collection_name="ace_etf_docs"
                    )
                else:
                    vector_store.add_documents(batch)

                success = True
                time.sleep(2)
            except ResourceExhausted:
                retry_count += 1
                print(f"  [경고] API 1분 요청 한도 초과. 60초 대기 후 재시도 ({retry_count}/{max_retries})...")
                time.sleep(60)
            except Exception as e:
                retry_count += 1
                print(f"  [에러 발생] {e}. 10초 대기 후 재시도 ({retry_count}/{max_retries})...")
                time.sleep(10)
        
        if not success:
            print("치명적 오류: 최대 재시도 횟수를 초과하여 DB 구축을 중단합니다. 기존 DB는 안전하게 유지됩니다.")
            shutil.rmtree(temp_persist_dir)
            return

    # 모든 저장이 성공적으로 끝난 후 기존 DB를 안전하게 덮어쓰기
    persist_dir = "./chroma_db"
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
    os.rename(temp_persist_dir, persist_dir)
    print("완료! 메타데이터가 포함된 새 'chroma_db' 교체가 안전하게 완료되었습니다.")

if __name__ == "__main__":
    main()