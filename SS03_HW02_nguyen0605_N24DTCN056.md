# BÁO CÁO BÀI TẬP: CƠ CHẾ TOKENIZATION & CONTEXT WINDOW

**Môn học:** Kỹ năng ứng dụng AI  
**Sinh viên thực hiện:** Nguyễn Văn A (Mã số: N24DTCN056)  
**Tên bài tập:** Bài 2: Tính toán — Cơ chế Tokenization & Context Window  

---

## Phần 1: Tiêu đề bài tập và Yêu cầu đề bài

### Đề bài:
Học viên phát triển một Chatbot hỗ trợ tóm tắt tài liệu hướng dẫn kỹ thuật dài cho sinh viên Rikkei Academy. Tài liệu kỹ thuật bằng Tiếng Việt chứa khoảng 8,000 từ thô (tương đương khoảng 12,000 tokens do đặc thù tokenization của Tiếng Việt tốn nhiều tokens hơn Tiếng Anh). Chatbot sử dụng mô hình local Qwen2.5-Coder:7B chạy qua Ollama có Context Window mặc định là 8,192 tokens. Học viên gửi toàn bộ tài liệu và Prompt tóm tắt trong cùng một request.

**Yêu cầu:**
1. Giải thích cơ chế Tokenization là gì? Vì sao cùng một câu văn, Tiếng Việt thường tiêu tốn nhiều token hơn Tiếng Anh trên các bộ Tokenizer phổ biến của LLM hiện nay (ví dụ: Llama, Qwen)?
2. Với thông số bối cảnh trên, hiện tượng gì sẽ xảy ra khi gửi request tóm tắt tài liệu đến Ollama? Giải thích nguyên nhân dựa trên khái niệm Context Window.
3. Đề xuất ít nhất 2 giải pháp kỹ thuật cụ thể để khắc phục giới hạn Context Window trong trường hợp này mà vẫn hoàn thành được mục tiêu tóm tắt tài liệu.

---

## Phần 2: Nội dung cuộc trò chuyện thực tế với AI

### Prompt gửi AI:
```text
Chào AI, tôi đang làm một bài tập về cơ chế Tokenization và Context Window trong LLM. Tôi có một tình huống cụ thể: 
Tôi đang xây dựng chatbot tóm tắt tài liệu kỹ thuật tiếng Việt dài khoảng 8,000 từ (khoảng 12,000 tokens) cho sinh viên Rikkei Academy. Tôi sử dụng mô hình Qwen2.5-Coder:7B chạy qua Ollama với Context Window mặc định là 8,192 tokens. Khi gửi toàn bộ tài liệu và prompt tóm tắt trong một request, tôi gặp vấn đề giới hạn context.

Hãy giúp tôi giải quyết các yêu cầu sau để hoàn thành báo cáo:
1. Giải thích chi tiết cơ chế Tokenization. Tại sao cùng một câu văn, tiếng Việt lại tốn nhiều token hơn tiếng Anh trên các bộ Tokenizer như Llama hay Qwen?
2. Hiện tượng gì sẽ xảy ra khi tôi gửi request 12,000 tokens này vào mô hình có giới hạn 8,192 tokens? Giải thích dựa trên khái niệm Context Window.
3. Đề xuất ít nhất 2 giải pháp kỹ thuật cụ thể để giải quyết giới hạn này (ví dụ: Chunking & MapReduce, hoặc cấu hình trong Ollama Modelfile) để chatbot vẫn tóm tắt thành công tài liệu.
```

### Phản hồi của AI:
```text
Chào bạn, dưới đây là lời giải thích chi tiết và các giải pháp kỹ thuật cụ thể để bạn đưa vào báo cáo bài tập của mình một cách hoàn chỉnh và chuyên nghiệp nhất:

---

### 1. Giải thích cơ chế Tokenization và đặc thù tiếng Việt

#### Cơ chế Tokenization là gì?
Tokenization là quá trình chia nhỏ một văn bản thô (input text) thành các đơn vị nhỏ hơn gọi là **Token**. Token có thể là một từ nguyên vẹn, một phần của từ (sub-word), hoặc thậm chí là một ký tự đơn lẻ (character) hay byte. 
Các mô hình ngôn ngữ lớn (LLM) không trực tiếp hiểu chữ viết, chúng làm việc với các con số. Sau khi phân tách văn bản thành các Token, mỗi Token sẽ được ánh xạ thành một mã số ID (Token ID) duy nhất dựa trên một bảng từ vựng sẵn có (Vocabulary) của mô hình.

Hầu hết các LLM hiện đại (như Llama, Qwen, GPT) sử dụng thuật toán phân tách sub-word như **Byte-Pair Encoding (BPE)** hoặc **WordPiece**. Các thuật toán này sẽ ưu tiên gộp các ký tự xuất hiện thường xuyên cùng nhau thành một token duy nhất để tối ưu hóa hiệu năng lưu trữ và tính toán.

#### Tại sao Tiếng Việt tiêu tốn nhiều token hơn Tiếng Anh?
Cùng một câu văn có ý nghĩa tương đương, tiếng Việt thường tốn gấp 1.5 đến 2 lần lượng token so với tiếng Anh trên các bộ tokenizer phổ biến. Nguyên nhân chủ yếu do:

1. **Sự thiên vị ngôn ngữ trong tập dữ liệu huấn luyện (Training Data Bias):** 
   Các bộ Tokenizer của Llama, Qwen... được huấn luyện chủ yếu trên kho dữ liệu khổng lồ bằng tiếng Anh và các ngôn ngữ hệ Latinh phổ biến khác. Do đó, bảng từ vựng (Vocabulary) của mô hình chứa rất nhiều từ nguyên bản (whole words) tiếng Anh. Ngược lại, lượng dữ liệu tiếng Việt chiếm tỉ lệ rất nhỏ, dẫn đến việc bộ Tokenizer không có sẵn nhiều từ tiếng Việt nguyên vẹn trong từ điển.

2. **Cách ghép từ và dấu thanh trong tiếng Việt:**
   - Tiếng Việt sử dụng các ký tự Latinh có dấu thanh (như á, à, ả, ã, ạ, đ, ô, ơ, ư...). Trong mã hóa UTF-8, các ký tự có dấu thường phức tạp và bị phân tách thành các byte riêng lẻ. Thuật toán BPE sẽ phân tách các chữ có dấu thành nhiều sub-word hoặc byte token riêng biệt.
   - Ví dụ: Từ "đường" có thể bị chia thành nhiều token nhỏ như ["đ", "ư", "ờn", "g"] thay vì là 1 token duy nhất như từ "road" trong tiếng Anh.
   - Thêm vào đó, tiếng Việt là ngôn ngữ đơn âm tiết, từ phức được ghép bởi các từ đơn cách nhau bằng khoảng trắng (ví dụ: "công nghệ học máy" gồm 4 âm tiết/từ đơn). Tokenizer thường xử lý khoảng trắng như một phần của token, làm tăng tổng số token phát sinh.

---

### 2. Phân tích lỗi tràn Context Window và hậu quả

#### Context Window là gì?
Context Window (Cửa sổ ngữ cảnh) là giới hạn tối đa về số lượng token (bao gồm cả Input Prompt và Output Response) mà một mô hình LLM có thể xử lý và "ghi nhớ" trong một lượt hội thoại đơn lẻ.

#### Hiện tượng xảy ra khi gửi request 12,000 tokens vào mô hình Qwen2.5-Coder:7B (mặc định 8,192 tokens):
Khi bạn gửi một request có kích thước vượt quá giới hạn Context Window của Ollama (ở đây là tài liệu 12,000 tokens + prompt tóm tắt, vượt xa giới hạn mặc định 8,192):

1. **Hiện tượng Tràn Context (Context Overflow / Truncation):**
   Ollama hoặc mô hình Qwen2.5-Coder sẽ tự động thực hiện cơ chế **Cắt xén ngữ cảnh (Truncation)** để ép dữ liệu đầu vào vừa vặn với kích thước tối đa 8,192 tokens. Thông thường, mô hình sẽ giữ lại phần cuối hoặc phần đầu của tài liệu và cắt bỏ hoàn toàn phần còn lại.

2. **Hậu quả đối với chất lượng tóm tắt:**
   - **Mất mát thông tin nghiêm trọng:** Do một phần lớn tài liệu (khoảng 4,000 - 5,000 tokens, tương đương hơn 30-40% nội dung) bị cắt bỏ trước khi mô hình xử lý, bản tóm tắt đầu ra sẽ hoàn toàn bỏ sót các ý quan trọng nằm ở phần bị cắt.
   - **Mất tính logic:** Bản tóm tắt có thể bị đứt gãy mạch logic, không nhất quán vì mô hình không "đọc" được toàn vẹn tài liệu từ đầu đến cuối.
   - **Lỗi sinh văn bản (Hallucination):** Mô hình có thể cố gắng suy đoán phần nội dung bị thiếu, dẫn đến hiện tượng tạo ra thông tin không chính xác hoặc không có trong tài liệu gốc.
   - **Không có chỗ cho Output:** Nếu Input chiếm trọn cả 8,192 tokens sau khi bị cắt xén, mô hình sẽ không còn không gian bộ nhớ (Context Window còn lại) để sinh ra câu trả lời tóm tắt, dẫn đến lỗi phản hồi trống hoặc câu trả lời bị cắt nửa chừng.

---

### 3. Đề xuất giải pháp kỹ thuật

Để giải quyết vấn đề này mà vẫn đảm bảo tóm tắt trọn vẹn tài liệu, bạn có thể áp dụng hai giải pháp kỹ thuật cụ thể dưới đây:

#### Giải pháp 1: Áp dụng kỹ thuật Chunking kết hợp Map-Reduce
Thay vì gửi toàn bộ tài liệu cùng một lúc, chúng ta chia nhỏ tài liệu ra để xử lý theo từng phần và tổng hợp lại.

- **Bước 1: Chia nhỏ (Chunking):** Chia tài liệu 12,000 tokens thành các đoạn nhỏ hơn (ví dụ: 4 đoạn, mỗi đoạn khoảng 3,000 tokens). Đảm bảo có một lượng chồng lấn (overlap) khoảng 10-15% giữa các đoạn để không bị mất ngữ cảnh ở các điểm giao thoa.
- **Bước 2: Tóm tắt từng phần (Map):** Gửi từng đoạn nhỏ kèm Prompt yêu cầu tóm tắt riêng lẻ đến chatbot. Kết quả thu được là 4 bản tóm tắt ngắn tương ứng với 4 đoạn tài liệu.
- **Bước 3: Tổng hợp (Reduce):** Gộp 4 bản tóm tắt ngắn này lại thành một văn bản mới (tổng dung lượng lúc này chỉ còn khoảng 1,500 - 2,000 tokens). Gửi văn bản gộp này kèm theo prompt cuối cùng: *"Hãy tổng hợp các ý chính từ các bản tóm tắt thành phần dưới đây để tạo ra một bản tóm tắt toàn diện nhất."*

**Ưu điểm:** Hoàn toàn vượt qua giới hạn cứng của Context Window mà không cần nâng cấp phần cứng mạnh mẽ hơn.

#### Giải pháp 2: Cấu hình tăng Context Window thông qua Ollama Modelfile
Mô hình Qwen2.5-Coder:7B thực tế được huấn luyện với kiến trúc hỗ trợ context window lên tới 128K tokens. Tuy nhiên, Ollama thiết lập mặc định cấu hình chạy (runtime) ở mức 8,192 tokens để tiết kiệm dung lượng VRAM GPU của máy host. Bạn có thể chủ động cấu hình tăng giới hạn này lên 16,000 hoặc 32,000 tokens thông qua việc tạo một custom model bằng `Modelfile`.

- **Bước 1:** Tạo một file có tên là `Modelfile` (không có đuôi mở rộng) với nội dung sau:
  ```dockerfile
  FROM qwen2.5-coder:7b
  # Thiết lập kích thước context window lên 16,384 tokens
  PARAMETER num_ctx 16384
  PARAMETER temperature 0.3
  ```
- **Bước 2:** Mở Terminal tại thư mục chứa file `Modelfile` này và chạy lệnh build mô hình mới:
  ```bash
  ollama create qwen2.5-coder-16k -f ./Modelfile
  ```
- **Bước 3:** Chạy mô hình mới được cấu hình:
  ```bash
  ollama run qwen2.5-coder-16k
  ```

**Lưu ý:** Việc tăng `num_ctx` lên 16,384 sẽ yêu cầu máy chủ chạy Ollama tiêu tốn nhiều VRAM GPU hơn trong quá trình tính toán cơ chế Attention. Do đó, cần đảm bảo phần cứng máy chạy chatbot (Local PC/Server) có đủ tài nguyên.

---
Hy vọng những giải thích và giải pháp trên sẽ giúp bạn hoàn thành xuất sắc bài tập của mình!
```
