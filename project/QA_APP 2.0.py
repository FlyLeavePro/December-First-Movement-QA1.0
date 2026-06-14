import sys
import os
import requests
from typing import Any, Dict, List, Optional
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import Runnable
from langchain_core.documents import Document
from langchain.chains.retrieval_qa.base import RetrievalQA

# PyQt5界面
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout,
                               QLabel, QTextEdit, QPushButton, QWidget,
                               QMessageBox, QListWidget)

# ===================== 全局配置 =====================
VECTOR_DB_PATH = "red_archive_db"
TEXT_DATA_DIR = r"C:/Users/26850/Desktop/red_archive_texts"
EMBED_MODEL_NAME = "shibing624/text2vec-base-chinese"
ARK_API_KEY = "321e5b1a-a70c-4e18-b582-f1845470d810"
ARK_MODEL_NAME = "doubao-1-5-lite-32k-250115"
ARK_API_URL = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"


def create_vector_database(data_dir: str, force_rebuild: bool = False) -> bool:
    if os.path.exists(VECTOR_DB_PATH) and not force_rebuild:
        print(f"向量库 {VECTOR_DB_PATH} 已存在，无需重建")
        return True

    try:
        print("开始加载红色档案txt文档...")
        loader = DirectoryLoader(
            data_dir,
            glob="*.txt",
            loader_kwargs={"autodetect_encoding": True}
        )
        docs: List[Document] = loader.load()
        if not docs:
            print("目录下未找到任何txt文件")
            return False

        print(f"成功加载文档总数：{len(docs)}，开始向量化...")
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
        db = FAISS.from_documents(docs, embeddings)
        db.save_local(VECTOR_DB_PATH)
        print("向量数据库创建并持久化保存完成")
        return True
    except Exception as e:
        print(f"建库异常：{str(e)}")
        return False


class DoubaoCloudLLM(Runnable):
    """自定义LangChain兼容Runnable豆包ARK大模型调用类"""
    def __init__(self, api_key: str):
        self.api_key = api_key

    def invoke(self, input: str | Dict[str, Any], config: Optional[Dict] = None, **kwargs) -> str:
        if isinstance(input, dict):
            prompt = input.get("query", str(input))
        else:
            prompt = str(input)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": ARK_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3
        }
        try:
            resp = requests.post(ARK_API_URL, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            res_json = resp.json()
            return res_json["choices"][0]["message"]["content"]
        except Exception as e:
            err_msg = f"大模型调用失败：{str(e)}"
            print(err_msg)
            return err_msg


def init_rag_chain() -> Optional[RetrievalQA]:
    try:
        print("加载本地FAISS向量库...")
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
        vector_db = FAISS.load_local(
            folder_path=VECTOR_DB_PATH,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )
        retriever = vector_db.as_retriever(search_kwargs={"k": 3})

        print("初始化豆包云端大模型...")
        llm = DoubaoCloudLLM(api_key=ARK_API_KEY)

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        print("RAG问答链路初始化完成")
        return qa_chain
    except Exception as e:
        print(f"RAG初始化失败：{str(e)}")
        return None


def ask_rag(qa_chain: RetrievalQA, question: str) -> dict:
    try:
        result = qa_chain.invoke({"query": question})
        source_paths = [doc.metadata.get("source", "未知文档") for doc in result["source_documents"]]
        return {
            "answer": result["result"],
            "sources": source_paths
        }
    except Exception as e:
        return {"error": str(e)}


# ===================== PyQt5 可视化界面 =====================
class RedArchiveRAGWindow(QMainWindow):
    def __init__(self, qa_chain: RetrievalQA):
        super().__init__()
        self.qa = qa_chain
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("红色档案智能RAG问答系统")
        self.setFixedSize(820, 620)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 12, 12, 12)

        layout.addWidget(QLabel("📝 输入提问："))
        self.input_edit = QTextEdit()
        self.input_edit.setPlaceholderText("例如：扎西会议的历史意义是什么？")
        self.input_edit.setMaximumHeight(90)
        layout.addWidget(self.input_edit)

        self.query_btn = QPushButton("发起问答查询")
        self.query_btn.clicked.connect(self.on_query_click)
        layout.addWidget(self.query_btn)

        layout.addWidget(QLabel("🤖 AI回答："))
        self.ans_edit = QTextEdit()
        self.ans_edit.setReadOnly(True)
        layout.addWidget(self.ans_edit)

        layout.addWidget(QLabel("📚 参考档案来源："))
        self.src_list = QListWidget()
        layout.addWidget(self.src_list)

    def on_query_click(self):
        question = self.input_edit.toPlainText().strip()
        if not question:
            QMessageBox.warning(self, "提示", "请输入提问内容！")
            return

        self.query_btn.setEnabled(False)
        self.ans_edit.setText("正在检索档案并生成回答，请稍候...")
        self.src_list.clear()

        res = ask_rag(self.qa, question)
        self.query_btn.setEnabled(True)

        if "error" in res:
            QMessageBox.critical(self, "查询异常", res["error"])
            self.ans_edit.setText(f"出错：{res['error']}")
            return

        self.ans_edit.setText(res["answer"])
        self.src_list.addItems(res["sources"])


if __name__ == "__main__":
    build_ok = create_vector_database(TEXT_DATA_DIR, force_rebuild=False)
    if not build_ok:
        sys.exit("向量库构建失败，程序退出")

    rag_chain = init_rag_chain()
    if rag_chain is None:
        sys.exit("RAG问答系统初始化失败，程序退出")

    app = QApplication(sys.argv)
    win = RedArchiveRAGWindow(rag_chain)
    win.show()
    sys.exit(app.exec_())