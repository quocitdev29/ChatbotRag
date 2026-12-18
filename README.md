# 🏗️ Construction-RAG

> Hệ thống Hỏi đáp Thông minh về Tiêu chuẩn Xây dựng Việt Nam (TCVN 9343:2012) sử dụng công nghệ RAG (Retrieval-Augmented Generation)

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Tính năng](#-tính-năng)
- [Kiến trúc](#-kiến-trúc)
- [Công nghệ](#-công-nghệ)
- [Cài đặt](#-cài-đặt)
- [Sử dụng](#-sử-dụng)
- [API Documentation](#-api-documentation)
- [Demo](#-demo)
- [Cấu hình](#-cấu-hình)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)
- [Đóng góp](#-đóng-góp)
- [License](#-license)

---

## 🎯 Giới thiệu

**Construction-RAG** là hệ thống hỏi đáp thông minh chuyên về **TCVN 9343:2012 - Kết cấu bê tông và bê tông cốt thép, hướng dẫn công tác bảo trì**. Hệ thống sử dụng công nghệ RAG (Retrieval-Augmented Generation) kết hợp với các mô hình LLM hiện đại để cung cấp câu trả lời chính xác, có trích dẫn nguồn.

### 🎓 Mục đích

- ✅ **Tra cứu nhanh** các quy định trong tiêu chuẩn xây dựng
- ✅ **Hỏi đáp tự nhiên** bằng tiếng Việt
- ✅ **Trích dẫn chính xác** từ tài liệu gốc (trang, mục, điều)
- ✅ **Tiết kiệm thời gian** cho kỹ sư, kiến trúc sư, sinh viên
- ✅ **Học tập và nghiên cứu** tiêu chuẩn xây dựng Việt Nam

### 🌟 Điểm nổi bật

- 🤖 **Multi-LLM Support**: Gemini, Groq, OpenRouter, OpenAI, Ollama
- 🔍 **Hybrid Search**: Kết hợp Vector Search + Keyword Search
- 📚 **Document Processing**: Xử lý PDF với Docling (IBM)
- 💬 **Chat Interface**: Giao diện chat hiện đại, real-time
- 🌐 **RESTful API**: API chuẩn REST, dễ tích hợp
- 🔌 **WebSocket Support**: Real-time chat với WebSocket
- 🇻🇳 **Vietnamese Optimized**: Tối ưu cho tiếng Việt

---

## ✨ Tính năng

### 🎯 Core Features

#### 1. **Hỏi đáp thông minh**
```
❓ User: "Mục đích của công tác bảo trì kết cấu bê tông là gì?"

🤖 AI: "Công tác bảo trì kết cấu bê tông có các mục đích chính sau:

1. **Duy trì độ bền**: Đảm bảo công trình giữ được khả năng chịu lực 
   theo thiết kế trong suốt thời gian sử dụng...
   
2. **Ngăn ngừa hư hỏng**: Phát hiện sớm các dấu hiệu xuống cấp như 
   vết nứt, bong tróc, ăn mòn cốt thép...

📚 Nguồn: TCVN 9343:2012, Trang 5, Mục 1.1 - Điểm 0.892"
```

#### 2. **Trích dẫn chính xác**
Mỗi câu trả lời đều kèm theo:
- 📄 Số trang trong tài liệu gốc
- 📌 Mục, điều, khoản cụ thể
- 📊 Điểm tương đồng (relevance score)
- 📝 Đoạn trích nguyên văn

#### 3. **Multi-turn Conversation**
```
Turn 1: "Bê tông cần bảo trì như thế nào?"
Turn 2: "Tần suất kiểm tra bao lâu một lần?"
Turn 3: "Chi phí bảo trì thế nào?"
```

#### 4. **Session Management**
- Lưu lịch sử hội thoại
- Quản lý nhiều phiên chat
- Context-aware responses

#### 5. **Real-time Streaming**
- Streaming response (token-by-token)
- WebSocket support
- Low latency

### 🛠️ Advanced Features

- **Hybrid Retrieval**: Vector Search + BM25 Keyword Search
- **Semantic Chunking**: Chia nhỏ tài liệu theo ngữ nghĩa
- **Reranking**: Sắp xếp lại kết quả tìm kiếm
- **Multi-modal**: Hỗ trợ text, tables, images
- **Batch Processing**: Xử lý nhiều documents
- **Caching**: Cache embeddings và responses

---

## 🏛️ Kiến trúc

### High-level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         USER LAYER                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Web UI     │  │  REST API    │  │  WebSocket   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                       API LAYER (FastAPI)                   │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  /chat  │  /conversation  │  /session/*  │  /ws/*   │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     SERVICE LAYER                           │
│  ┌────────────────┐  ┌────────────────┐  ┌──────────────┐ │
│  │  TextQAService │  │  RAGService    │  │  DocService  │ │
│  └────────────────┘  └────────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
                            │
            ┌───────────────┼───────────────┐
            ▼               ▼               ▼
┌──────────────────┐ ┌──────────────┐ ┌──────────────┐
│   RETRIEVAL      │ │  GENERATION  │ │  PROCESSING  │
│                  │ │              │ │              │
│ • Vector Search  │ │ • Gemini     │ │ • Docling    │
│ • Keyword Search │ │ • Groq       │ │ • OCR        │
│ • Hybrid Search  │ │ • OpenRouter │ │ • Chunking   │
│ • Reranking      │ │ • Ollama     │ │ • Embedding  │
└──────────────────┘ └──────────────┘ └──────────────┘
            │               │               │
            └───────────────┼───────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                      DATA LAYER                             │
│  ┌────────────────┐  ┌────────────────┐  ┌──────────────┐ │
│  │  Qdrant        │  │  Local Files   │  │  Cache       │ │
│  │  (Vector DB)   │  │  (chunks.json) │  │  (Optional)  │ │
│  └────────────────┘  └────────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### RAG Pipeline

```
┌─────────────┐
│ User Query  │  "Mục đích bảo trì kết cấu bê tông?"
└──────┬──────┘
       │
       ▼
┌──────────────────┐
│ Query Embedding  │  → Jina Embeddings v3 (1024 dim)
└────────┬─────────┘
         │
         ▼
┌────────────────────────┐
│  Hybrid Retrieval      │
│  ┌──────────────────┐  │
│  │ Vector Search    │  │  → Qdrant (Cosine Similarity)
│  │ + Keyword Search │  │  → BM25
│  └──────────────────┘  │
│         │              │
│         ▼              │
│  ┌──────────────────┐  │
│  │   Reranking      │  │  → Sort by relevance
│  └──────────────────┘  │
└────────┬───────────────┘
         │
         ▼ Top K chunks
┌──────────────────────┐
│  Prompt Engineering  │  → RAG Prompt Template
│  ┌────────────────┐  │
│  │ System Prompt  │  │
│  │ + Context      │  │
│  │ + Query        │  │
│  └────────────────┘  │
└────────┬─────────────┘
         │
         ▼
┌──────────────────┐
│  LLM Generation  │  → Gemini / Groq / Ollama
└────────┬─────────┘
         │
         ▼
┌────────────────────┐
│  Response Format   │  → Answer + Sources + Citations
└────────────────────┘
```

---

## 🔧 Công nghệ

### Backend Stack

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| **Framework** | FastAPI | 0.115+ | REST API framework |
| **Language** | Python | 3.11+ | Programming language |
| **LLM** | Gemini | 3.5-flash-lite | Language model (default) |
| **Embeddings** | Jina AI | v3 (1024d) | Text embeddings |
| **Vector DB** | Qdrant | 1.7.0 | Vector storage & search |
| **PDF Parser** | Docling | 2.150+ | Document processing |
| **OCR** | EasyOCR | 1.7.1 | Vietnamese OCR |
| **HTTP Client** | httpx | 0.24+ | Async HTTP requests |

### Core Libraries

```python
# Web Framework
fastapi>=0.115.0
uvicorn>=0.30.0

# Document Processing
docling>=2.150.0
easyocr==1.7.1
pymupdf==1.23.8

# Embeddings & Vector Search
qdrant-client==1.7.0
sentence-transformers==2.2.2
torch>=2.0.0

# LLM Clients
httpx>=0.24.0
aiohttp>=3.9.0

# Utilities
pydantic>=2.9.0
python-dotenv==1.0.0
tqdm>=4.66.1
```

### Supported LLM Providers

| Provider | Model | Free Tier | Vietnamese Support |
|----------|-------|-----------|-------------------|
| **Gemini** | gemini-3.5-flash-lite | ✅ Yes | ✅ Excellent |
| **Groq** | openai/gpt-oss-120b | ✅ Yes | ✅ Good |
| **OpenRouter** | Various :free models | ✅ Limited | ⚠️ Varies |
| **Ollama** | qwen3:8b (local) | ✅ Unlimited | ✅ Good |
| **OpenAI** | gpt-4, gpt-3.5-turbo | ❌ Paid | ✅ Excellent |

---

## 🚀 Cài đặt

### Yêu cầu hệ thống

- **Python**: 3.11 hoặc cao hơn
- **RAM**: Tối thiểu 4GB (8GB khuyến nghị)
- **Disk**: 5GB trống (cho models và data)
- **OS**: Windows, Linux, macOS

### Bước 1: Clone Repository

```bash
git clone https://github.com/yourusername/Construction-RAG.git
cd Construction-RAG/backend
```

### Bước 2: Tạo Virtual Environment

```bash
# Windows
python -m venv .venv
.\.venv\Scripts\activate

# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate
```

### Bước 3: Cài đặt Dependencies

```bash
pip install -r requirements.txt
```

### Bước 4: Cấu hình Environment

```bash
# Copy file mẫu
cp .env.example .env

# Chỉnh sửa file .env với editor
notepad .env  # Windows
nano .env     # Linux/macOS
```

**Cấu hình tối thiểu:**

```bash
# API Server
API_HOST=0.0.0.0
API_PORT=8000

# LLM - Chọn 1 trong các options sau:

# Option 1: Gemini (Khuyến nghị - Free tier)
LLM_PROVIDER=gemini
GOOGLE_API_KEY=AIzaSy...  # Lấy tại: https://aistudio.google.com/apikey
GEMINI_MODEL=gemini-3.5-flash-lite

# Option 2: Groq (Free plan)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...  # Lấy tại: https://console.groq.com/keys
GROQ_MODEL=openai/gpt-oss-120b

# Option 3: Ollama (Local - không cần key)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b

# Jina Embeddings
JINA_API_KEY=jina_...  # Lấy tại: https://jina.ai/
JINA_USE_LOCAL=false

# Qdrant Vector DB
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=construction_docs
```

### Bước 5: Khởi động Qdrant

**Option A: Docker (Khuyến nghị)**

```bash
docker run -d -p 6333:6333 --name qdrant qdrant/qdrant
```

**Option B: Qdrant Cloud (Miễn phí)**

1. Đăng ký tại: https://cloud.qdrant.io/
2. Tạo cluster miễn phí
3. Sao chép URL và API key
4. Cập nhật `.env`:

```bash
QDRANT_USE_CLOUD=true
QDRANT_CLOUD_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your_api_key
```

### Bước 6: Index Documents

```bash
# Đảm bảo đã có file chunks.json trong storage/processed/
# Nếu chưa có, chạy document processing trước

# Index vào Qdrant
python scripts/index_documents.py --recreate --batch-size 32
```

### Bước 7: Chạy Server

```bash
python -m app.main
```

Hoặc với auto-reload:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Bước 8: Truy cập

🌐 **Web UI**: http://localhost:8000  
📚 **API Docs**: http://localhost:8000/docs  
📖 **ReDoc**: http://localhost:8000/redoc  

---

## 📖 Sử dụng

### 1. Web Interface

Truy cập: **http://localhost:8000**

```
1. Nhập câu hỏi vào ô chat
2. Chọn số lượng nguồn tài liệu (3-8)
3. Nhấn "Gửi" hoặc Ctrl+Enter
4. Nhận câu trả lời kèm nguồn trích dẫn
```

### 2. REST API

**Simple Chat:**

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Mục đích bảo trì kết cấu bê tông?",
    "top_k": 3
  }'
```

**With Session:**

```bash
# Create session
SESSION_ID=$(curl -X POST http://localhost:8000/session/new | jq -r .session_id)

# Chat with session
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"query\": \"Làm thế nào để kiểm tra vết nứt?\",
    \"top_k\": 3,
    \"session_id\": \"$SESSION_ID\"
  }"
```

### 3. Python Client

```python
import requests

BASE_URL = "http://localhost:8000"

# Simple chat
response = requests.post(
    f"{BASE_URL}/chat",
    json={
        "query": "Phương pháp sửa chữa vết nứt bê tông?",
        "top_k": 5
    }
)

result = response.json()
print(f"Answer: {result['answer']}")
print(f"\nSources: {len(result['sources'])} documents")

for source in result['sources']:
    print(f"- {source['section']} (Page {source['page']})")
```

### 4. WebSocket Chat

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/chat/my-session');

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === 'answer') {
    console.log('Answer:', data.answer);
    console.log('Sources:', data.sources);
  }
};

ws.send(JSON.stringify({
  query: "Quy trình bảo trì định kỳ?",
  top_k: 3
}));
```

---

## 📡 API Documentation

### Endpoints Overview

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web chat interface |
| GET | `/health` | Health check |
| POST | `/chat` | Simple Q&A |
| POST | `/chat/stream` | Streaming response |
| POST | `/conversation` | Multi-turn chat |
| POST | `/session/new` | Create chat session |
| GET | `/session/{id}` | Get session history |
| DELETE | `/session/{id}` | Delete session |
| WS | `/ws/chat/{id}` | WebSocket chat |

Xem chi tiết: [API_GUIDE.md](API_GUIDE.md)

---

## 🎨 Demo

### Screenshot

```
╔══════════════════════════════════════════════════════════╗
║  🏗️ Construction-RAG Chat            ● Đã kết nối       ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  👤 User:                                                ║
║  Mục đích của công tác bảo trì kết cấu bê tông là gì?   ║
║  10:30                                                   ║
║                                                          ║
║  🤖 Assistant:                                           ║
║  Công tác bảo trì kết cấu bê tông có các mục đích       ║
║  chính sau:                                              ║
║                                                          ║
║  1. Duy trì độ bền và khả năng chịu lực của công trình  ║
║  2. Ngăn ngừa và phát hiện sớm các hư hỏng              ║
║  3. Kéo dài tuổi thọ công trình                         ║
║  4. Đảm bảo an toàn cho người sử dụng                   ║
║                                                          ║
║  📚 Nguồn tài liệu:                                      ║
║  [1] Mục 1.1 - Mục đích (Trang 5) - Score: 0.892       ║
║  [2] Mục 1.2 - Phạm vi (Trang 5) - Score: 0.765        ║
║  [3] Mục 2.1 - Quy trình (Trang 8) - Score: 0.721      ║
║  10:30                                                   ║
║                                                          ║
╠══════════════════════════════════════════════════════════╣
║  Số nguồn: [3 ▼]              Session: abc123...        ║
║  ┌────────────────────────────────────────────────────┐ ║
║  │ Nhập câu hỏi của bạn...                            │ ║
║  └────────────────────────────────────────────────────┘ ║
║                                          [Gửi]          ║
╚══════════════════════════════════════════════════════════╝
```

### Example Queries

```
✅ "Mục đích của công tác bảo trì là gì?"
✅ "Làm thế nào để kiểm tra vết nứt bê tông?"
✅ "Phương pháp sửa chữa vết nứt?"
✅ "Tần suất kiểm tra định kỳ?"
✅ "Quy trình bảo trì kết cấu?"
✅ "Các loại hư hỏng thường gặp?"
✅ "Chi phí bảo trì ước tính?"
```

---

## ⚙️ Cấu hình

### LLM Configuration

```bash
# Gemini (Free, recommended for Vietnamese)
LLM_PROVIDER=gemini
GOOGLE_API_KEY=AIzaSy...
GEMINI_MODEL=gemini-3.5-flash-lite

# Groq (Free, fast)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
GROQ_MODEL=openai/gpt-oss-120b

# Ollama (Local, private)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b
```

### RAG Configuration

```bash
# Retrieval
RAG_TOP_K=5                    # Number of chunks to retrieve
RAG_SCORE_THRESHOLD=0.3        # Minimum similarity score
TOP_K_RETRIEVAL=10             # Initial retrieval count
TOP_K_RERANK=5                 # After reranking

# Chunking
CHUNK_SIZE=1000                # Max chunk size (characters)
CHUNK_OVERLAP=200              # Overlap between chunks

# LLM Parameters
LLM_TEMPERATURE=0.1            # Lower = more focused
LLM_MAX_TOKENS=2048            # Max response length
LLM_TIMEOUT=60                 # Request timeout (seconds)
LLM_MAX_RETRIES=3              # Retry attempts
```

### Advanced Configuration

Xem chi tiết: [.env.example](.env.example)

---

## 🐛 Troubleshooting

### Common Issues

#### 1. Server won't start

**Error**: `ModuleNotFoundError: No module named 'app'`

**Solution**:
```bash
# Đảm bảo chạy từ backend directory
cd backend
python -m app.main
```

#### 2. API Key errors

**Error**: `LLMConfigurationError: Thiếu GOOGLE_API_KEY`

**Solution**:
```bash
# Lấy key miễn phí tại:
# https://aistudio.google.com/apikey

# Thêm vào .env
GOOGLE_API_KEY=AIzaSy...
```

#### 3. Qdrant connection failed

**Error**: `ConnectionError: Cannot connect to Qdrant`

**Solution**:
```bash
# Khởi động Qdrant
docker run -d -p 6333:6333 qdrant/qdrant

# Hoặc dùng Qdrant Cloud
QDRANT_USE_CLOUD=true
QDRANT_CLOUD_URL=https://...
```

#### 4. No chunks found

**Error**: `FileNotFoundError: storage/processed/chunks.json`

**Solution**:
```bash
# Chạy document processing
python scripts/index_documents.py

# Hoặc đảm bảo file chunks.json tồn tại
ls storage/processed/chunks.json
```

#### 5. Vietnamese text garbled

**Solution**:
```bash
# Đảm bảo encoding UTF-8
export PYTHONIOENCODING=utf-8  # Linux/macOS
set PYTHONIOENCODING=utf-8     # Windows
```

### Debug Mode

```bash
# Enable debug logging
LOG_LEVEL=DEBUG python -m app.main

# Check logs
tail -f logs/app.log
```

### Test Script

```bash
# Run automated tests
python test_api.py

# Interactive chat mode
python test_api.py interactive
```

---

## 🗺️ Roadmap

### ✅ Completed (v1.0)

- [x] Document processing pipeline (Docling)
- [x] Vector database integration (Qdrant)
- [x] Multi-provider LLM support
- [x] REST API (FastAPI)
- [x] Web chat interface
- [x] Session management
- [x] WebSocket support
- [x] Vietnamese optimization

### 🚧 In Progress (v1.1)

- [ ] Multi-document support (nhiều tiêu chuẩn)
- [ ] Advanced search filters (by chapter, section)
- [ ] Export chat history (PDF, DOCX)
- [ ] User authentication
- [ ] Admin dashboard

### 🔮 Future (v2.0)

- [ ] Voice input/output
- [ ] Mobile app (React Native)
- [ ] Multi-language support
- [ ] Graph RAG integration
- [ ] Fine-tuned models
- [ ] Comparison between standards
- [ ] Citation verification
- [ ] Collaborative features

---

## 🤝 Đóng góp

Chúng tôi hoan nghênh mọi đóng góp! 

### How to Contribute

1. **Fork** repository
2. **Create** feature branch (`git checkout -b feature/AmazingFeature`)
3. **Commit** changes (`git commit -m 'Add some AmazingFeature'`)
4. **Push** to branch (`git push origin feature/AmazingFeature`)
5. **Open** Pull Request

### Contribution Guidelines

- Tuân thủ PEP 8 style guide
- Viết docstrings cho functions/classes
- Thêm unit tests cho code mới
- Cập nhật documentation

### Areas We Need Help

- 🌐 Internationalization (i18n)
- 📱 Mobile app development
- 🎨 UI/UX improvements
- 📚 More construction documents
- 🧪 Testing and QA
- 📖 Documentation translation

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👥 Authors

- **Your Name** - *Initial work* - [YourGitHub](https://github.com/yourusername)

---

## 🙏 Acknowledgments

- **Docling (IBM)** - PDF parsing và document processing
- **Jina AI** - Text embeddings
- **Qdrant** - Vector database
- **FastAPI** - Web framework
- **Google Gemini** - Language model
- **TCVN** - Vietnamese construction standards

---

## 📞 Contact & Support

- **Email**: your.email@example.com
- **GitHub Issues**: [Report a bug](https://github.com/yourusername/Construction-RAG/issues)
- **Discussions**: [Join the conversation](https://github.com/yourusername/Construction-RAG/discussions)
- **Documentation**: [Full docs](https://your-docs-site.com)

---

## ⭐ Star History

If you find this project useful, please consider giving it a star! ⭐

---

## 📊 Project Stats

![GitHub stars](https://img.shields.io/github/stars/yourusername/Construction-RAG)
![GitHub forks](https://img.shields.io/github/forks/yourusername/Construction-RAG)
![GitHub issues](https://img.shields.io/github/issues/yourusername/Construction-RAG)
![GitHub pull requests](https://img.shields.io/github/issues-pr/yourusername/Construction-RAG)

---

<div align="center">

**Made with ❤️ for the Vietnamese construction community**

[⬆ Back to top](#-construction-rag)

</div>
