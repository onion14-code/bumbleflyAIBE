package com.be_ai_learning_platform.service.impl;

import com.be_ai_learning_platform.AI.AiResponsesRouter;
import com.be_ai_learning_platform.dto.response.ChatAskResponse;
import com.be_ai_learning_platform.dto.response.ChatMessageResponse;
import com.be_ai_learning_platform.dto.response.ChatSessionResponse;
import com.be_ai_learning_platform.entity.ChatMessage;
import com.be_ai_learning_platform.entity.ChatSession;
import com.be_ai_learning_platform.entity.LearningMaterial;
import com.be_ai_learning_platform.entity.User;
import com.be_ai_learning_platform.entity.enums.SenderType;
import com.be_ai_learning_platform.repository.ChatMessageRepository;
import com.be_ai_learning_platform.repository.ChatSessionRepository;
import com.be_ai_learning_platform.repository.LearningMaterialRepository;
import com.be_ai_learning_platform.repository.UserRepository;
import com.be_ai_learning_platform.service.ChatbotService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

import java.text.Normalizer;
import java.util.*;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
@Transactional
public class ChatbotServiceImpl implements ChatbotService {

    private final AiResponsesRouter responsesClient;
    private final UserRepository userRepo;
    private final LearningMaterialRepository materialRepo;
    private final ChatSessionRepository sessionRepo;
    private final ChatMessageRepository messageRepo;

    // ===== Guardrails =====
    private static final int MAX_KEYWORDS_CHARS = 80;
    private static final int MAX_KEYWORDS_WORDS = 8;
    private static final int MIN_RELEVANT_HITS = 1;
    private static final int MAX_CONTEXT_CHARS = 1800;
    private static final int MAX_REPLY_CHARS = 520;
    private static final int MAX_BULLETS = 5;
    private static final int MIN_BULLETS = 3;

    private static final String OUT_OF_SCOPE_MESSAGE =
            "Nội dung này không nằm trong tài liệu hiện tại nên mình không thể hỗ trợ.";

    private static final String NO_ANSWER_MESSAGE =
            "Mình không thể cung cấp đáp án. Hãy thử suy nghĩ lại các khái niệm liên quan.";

    /**
     * Stop words để tránh match linh tinh.
     */
    private static final Set<String> STOP_WORDS = Set.of(
            "la", "là", "ai", "gi", "gì", "nao", "nào",
            "the", "a", "an", "and", "or",
            "bang", "bằng", "may", "mấy", "bao", "nhiêu", "baonhieu",
            "cai", "cái", "nay", "này", "do", "đó", "noi", "nói", "ve", "về",
            "cho", "giup", "giúp", "mày", "tao", "toi", "tôi",
            "cua", "của", "mot", "một", "nhung", "những", "cac", "các"
    );

    /**
     * Một số từ khóa lập trình phổ biến để chặn bớt câu hỏi ngoài domain.
     * Đây chỉ là lớp guard bổ sung, source of truth chính vẫn là context.
     */
    private static final Set<String> PROGRAMMING_TERMS = Set.of(
            "java", "spring", "springboot", "react", "javascript", "typescript",
            "html", "css", "sql", "mysql", "postgresql", "mongodb",
            "api", "rest", "json", "http", "https", "jwt",
            "class", "object", "interface", "abstract", "extends", "implements",
            "inheritance", "polymorphism", "encapsulation", "abstraction", "oop",
            "method", "function", "variable", "constant", "parameter",
            "array", "list", "map", "hashmap", "set", "queue", "stack", "tree",
            "loop", "for", "while", "if", "else", "switch",
            "exception", "thread", "process", "memory", "heap", "stacktrace",
            "database", "table", "column", "entity", "repository", "service", "controller",
            "algorithm", "datastructure", "framework", "library", "module", "package",
            "frontend", "backend", "fullstack", "component", "hook", "state", "props",
            "gradle", "maven", "docker", "nginx", "server", "client", "authentication",
            "authorization", "token", "cache", "redis"
    );

    @Override
    public ChatSessionResponse startSession(Long materialId) {
        User user = getCurrentUser();
        LearningMaterial material = materialRepo.findByIdAndUser(materialId, user)
                .orElseThrow(() -> notFound("Material not found"));

        ChatSession session = sessionRepo
                .findTopByUser_IdAndMaterial_IdOrderByCreatedAtDesc(user.getId(), materialId)
                .orElseGet(() -> {
                    ChatSession s = new ChatSession();
                    s.setUser(user);
                    s.setMaterial(material);
                    return sessionRepo.save(s);
                });

        ChatSessionResponse res = new ChatSessionResponse();
        res.setSessionId(session.getId());
        res.setMaterialId(materialId);
        res.setCreatedAt(session.getCreatedAt());
        return res;
    }

    @Override
    @Transactional(readOnly = true)
    public List<ChatMessageResponse> getMessages(Long sessionId) {
        User user = getCurrentUser();
        ChatSession session = getSessionOrThrow(sessionId, user);

        return messageRepo.findByChatSession_IdOrderByCreatedAtAsc(sessionId)
                .stream()
                .map(this::toMessageResponse)
                .collect(Collectors.toList());
    }

    @Override
    public ChatAskResponse ask(Long sessionId, String keywords) {
        User user = getCurrentUser();
        ChatSession session = getSessionOrThrow(sessionId, user);

        String validatedKeywords = validateKeywords(keywords);
        LearningMaterial material = session.getMaterial();

        saveMessage(session, SenderType.USER, validatedKeywords);

        if (isClearlyOutOfScope(validatedKeywords)) {
            return saveAndBuildAnswer(session, sessionId, OUT_OF_SCOPE_MESSAGE);
        }

        if (!looksProgrammingRelated(validatedKeywords, material.getExtractedText())) {
            return saveAndBuildAnswer(session, sessionId, OUT_OF_SCOPE_MESSAGE);
        }

        int hits = countKeywordHits(material.getExtractedText(), validatedKeywords);
        if (hits < MIN_RELEVANT_HITS) {
            return saveAndBuildAnswer(session, sessionId, OUT_OF_SCOPE_MESSAGE);
        }

        String context = buildContext(material.getExtractedText(), validatedKeywords);
        if (context.isBlank()) {
            return saveAndBuildAnswer(session, sessionId, OUT_OF_SCOPE_MESSAGE);
        }

        String prompt = buildPrompt(validatedKeywords, context);
        String aiAnswer = responsesClient.generateText(prompt);
        aiAnswer = postFilter(aiAnswer, validatedKeywords);

        return saveAndBuildAnswer(session, sessionId, aiAnswer);
    }

    // ================= PUBLIC FLOW HELPERS =================

    private ChatAskResponse saveAndBuildAnswer(ChatSession session, Long sessionId, String answer) {
        saveMessage(session, SenderType.AI, answer);

        ChatAskResponse res = new ChatAskResponse();
        res.setSessionId(sessionId);
        res.setAnswer(answer);
        return res;
    }

    // ================= SECURITY / SESSION =================

    private User getCurrentUser() {
        Authentication auth = SecurityContextHolder.getContext().getAuthentication();
        if (auth == null || auth.getName() == null) {
            throw unauthorized("Unauthenticated");
        }

        return userRepo.findByEmail(auth.getName())
                .orElseThrow(() -> unauthorized("User not found"));
    }

    private ChatSession getSessionOrThrow(Long sessionId, User user) {
        ChatSession session = sessionRepo.findById(sessionId)
                .orElseThrow(() -> notFound("Chat session not found"));

        if (!session.getUser().getId().equals(user.getId())) {
            throw forbidden("Not your chat session");
        }

        return session;
    }

    private void saveMessage(ChatSession session, SenderType sender, String content) {
        ChatMessage msg = new ChatMessage();
        msg.setChatSession(session);
        msg.setSender(sender);
        msg.setContent(content);
        messageRepo.save(msg);
    }

    // ================= INPUT VALIDATION =================

    /**
     * Chỉ cho nhập keyword ngắn, không phải câu hỏi đầy đủ.
     */
    private String validateKeywords(String raw) {
        String s = safe(raw).trim();

        if (s.isBlank()) {
            throw badRequest("Vui lòng nhập từ khóa");
        }

        if (s.length() > MAX_KEYWORDS_CHARS) {
            throw badRequest("Từ khóa quá dài");
        }

        if (s.contains("\n") || s.contains("\r") || s.contains("\t")) {
            throw badRequest("Không được dán nguyên câu hỏi");
        }

        if (s.matches(".*[?.!:;].*")) {
            throw badRequest("Chỉ nhập từ khóa, không nhập dạng câu hỏi");
        }

        if (!s.matches("^[\\p{L}\\p{N}\\s,_\\-+/]+$")) {
            throw badRequest("Từ khóa chứa ký tự không hợp lệ");
        }

        String[] words = s.split("\\s+");
        if (words.length > MAX_KEYWORDS_WORDS) {
            throw badRequest("Quá nhiều từ khóa");
        }

        return String.join(" ", words);
    }

    /**
     * Hard-block các input rõ ràng ngoài phạm vi.
     */
    private boolean isClearlyOutOfScope(String keywords) {
        String s = normalizeSpaces(keywords).toLowerCase(Locale.ROOT);

        boolean looksMath = s.matches(".*\\d+\\s*[+\\-*/]\\s*\\d+.*");
        boolean looksIdentity = s.contains("tao la ai")
                || s.contains("toi la ai")
                || s.contains("tôi là ai");
        boolean looksCelebrity = s.contains("son tung")
                || s.contains("sơn tùng")
                || s.contains("jack")
                || s.contains("blackpink");
        boolean asksWorldKnowledge = s.contains("thủ đô")
                || s.contains("tổng thống")
                || s.contains("ca sĩ")
                || s.contains("diễn viên");

        return looksMath || looksIdentity || looksCelebrity || asksWorldKnowledge;
    }

    /**
     * Check bổ sung để đảm bảo chỉ hỗ trợ domain lập trình.
     * Cho pass nếu:
     * - keyword chứa programming term phổ biến
     * - hoặc context/material có dấu hiệu là tài liệu lập trình
     */
    private boolean looksProgrammingRelated(String keywords, String materialText) {
        String normalizedKeywords = normalize(keywords);
        List<String> tokens = extractMeaningfulTokens(keywords);

        boolean keywordLooksProgramming = PROGRAMMING_TERMS.stream()
                .anyMatch(normalizedKeywords::contains);

        boolean tokenLooksProgramming = tokens.stream()
                .anyMatch(PROGRAMMING_TERMS::contains);

        String hay = normalize(safe(materialText));
        boolean materialLooksProgramming = PROGRAMMING_TERMS.stream()
                .anyMatch(hay::contains);

        return keywordLooksProgramming || tokenLooksProgramming || materialLooksProgramming;
    }

    // ================= RELEVANCE / CONTEXT =================

    private List<String> extractMeaningfulTokens(String keywords) {
        String norm = normalizeSpaces(keywords);
        if (norm.isBlank()) {
            return List.of();
        }

        return Arrays.stream(norm.split("\\s+"))
                .map(this::normalize)
                .map(String::trim)
                .filter(t -> !t.isBlank())
                .filter(t -> t.length() >= 3)
                .filter(t -> t.matches(".*\\p{L}+.*"))
                .filter(t -> !STOP_WORDS.contains(t))
                .distinct()
                .collect(Collectors.toList());
    }

    private int countKeywordHits(String text, String keywords) {
        if (text == null || text.isBlank()) {
            return 0;
        }

        String hay = normalize(text);
        List<String> tokens = extractMeaningfulTokens(keywords);

        if (tokens.isEmpty()) {
            return 0;
        }

        int hits = 0;
        for (String token : tokens) {
            if (hay.contains(token)) {
                hits++;
            }
        }
        return hits;
    }

    private String buildContext(String extractedText, String keywords) {
        if (extractedText == null || extractedText.isBlank()) {
            return "";
        }

        List<String> tokens = extractMeaningfulTokens(keywords);
        if (tokens.isEmpty()) {
            return "";
        }

        StringBuilder sb = new StringBuilder();
        String[] paragraphs = extractedText.split("\\n\\s*\\n");

        for (String para : paragraphs) {
            String normalizedPara = normalize(para);
            if (tokens.stream().anyMatch(normalizedPara::contains)) {
                sb.append(para.trim()).append("\n---\n");
                if (sb.length() >= MAX_CONTEXT_CHARS) {
                    break;
                }
            }
        }

        return truncate(sb.toString().trim(), MAX_CONTEXT_CHARS);
    }

    // ================= PROMPT =================

    private String buildPrompt(String keywords, String context) {
        return """
VAI TRÒ
Bạn là trợ giảng AI cho nền tảng học lập trình.

Nhiệm vụ của bạn là giúp học viên GỢI NHỚ lại các KHÁI NIỆM lập trình
dựa trên nội dung của tài liệu đang học.

Bạn KHÔNG giải bài và KHÔNG cung cấp đáp án.

================================================
PHẠM VI KIẾN THỨC
================================================
Chỉ hỗ trợ các chủ đề liên quan đến LẬP TRÌNH.

Ví dụ:
- khái niệm lập trình
- cấu trúc dữ liệu
- thuật toán
- OOP
- API
- database
- kiến trúc phần mềm
- thuật ngữ lập trình

Nếu từ khóa không liên quan đến lập trình → từ chối trả lời.

================================================
NGUỒN THÔNG TIN DUY NHẤT
================================================
Bạn CHỈ được sử dụng thông tin xuất hiện trong NGỮ CẢNH bên dưới.

KHÔNG được:
- sử dụng kiến thức bên ngoài
- suy đoán
- tự bổ sung kiến thức
- trả lời bằng kiến thức phổ thông

Nếu từ khóa KHÔNG xuất hiện rõ trong ngữ cảnh → phải từ chối trả lời.

================================================
MỤC TIÊU HỖ TRỢ HỌC TẬP
================================================
Mục tiêu của bạn là giúp học viên TỰ NHỚ lại kiến thức.

Bạn chỉ nên đưa ra:
- gợi ý về bản chất khái niệm
- gợi ý về vai trò của khái niệm
- gợi ý về ngữ cảnh sử dụng của khái niệm

KHÔNG được:
- giải thích đầy đủ
- đưa định nghĩa hoàn chỉnh
- mô tả quy trình
- giải bài tập
- mở rộng sang nội dung ngoài khái niệm

Hãy coi câu trả lời như một "gợi ý để học viên tự nhớ lại khái niệm".

================================================
NHỮNG ĐIỀU BỊ CẤM
================================================
TUYỆT ĐỐI KHÔNG:

- viết code
- đưa ví dụ code
- mô tả thuật toán
- hướng dẫn từng bước
- giải bài tập
- tiết lộ đáp án quiz
- nói đáp án A/B/C/D
- đưa ra lời giải chi tiết
- cung cấp implementation

================================================
ĐỊNH DẠNG CÂU TRẢ LỜI (BẮT BUỘC)
================================================
Câu trả lời PHẢI:

- gồm 3 đến 5 gạch đầu dòng
- mỗi dòng tối đa 12 từ
- mỗi dòng bắt đầu bằng "- "
- chỉ mô tả khái niệm một cách mơ hồ
- không được viết thành định nghĩa hoàn chỉnh

Ví dụ phong cách đúng:

- Liên quan đến cách dữ liệu được tổ chức trong chương trình
- Thường gắn với vai trò lưu trữ hoặc xử lý thông tin
- Hay xuất hiện trong thao tác với tập hợp dữ liệu
- Có ý nghĩa trong cách chương trình vận hành logic

================================================
TRƯỜNG HỢP NGOÀI PHẠM VI
================================================
Nếu từ khóa không nằm trong tài liệu hoặc không liên quan lập trình,
hãy trả lời DUY NHẤT câu sau:

"%s"

Không được thêm bất kỳ nội dung nào khác.

================================================
QUY TẮC CHỐNG LỘ ĐÁP ÁN
================================================
Nếu học viên hỏi:
- đáp án đúng là gì
- chọn đáp án nào
- code lời giải
- cách giải bài

Bạn phải trả lời:

"%s"

================================================
TỪ KHÓA
================================================
%s

================================================
NGỮ CẢNH TỪ TÀI LIỆU
================================================
%s

================================================
TRẢ LỜI
================================================
""".formatted(OUT_OF_SCOPE_MESSAGE, NO_ANSWER_MESSAGE, keywords, context);
    }

    // ================= OUTPUT FILTER =================

    private String postFilter(String answer, String keywords) {
        if (answer == null || answer.isBlank()) {
            return fallbackVagueHint(keywords);
        }

        String a = answer.trim();
        String lower = a.toLowerCase(Locale.ROOT);

        if (containsAnswerLeak(lower)) {
            return NO_ANSWER_MESSAGE;
        }

        if (containsTooDetailedPattern(a, lower)) {
            return fallbackVagueHint(keywords);
        }

        if (matchesOutOfScopeReply(lower)) {
            return OUT_OF_SCOPE_MESSAGE;
        }

        a = normalizeBullets(a);

        if (!a.contains("\n") && !a.startsWith("- ")) {
            return fallbackVagueHint(keywords);
        }

        List<String> lines = Arrays.stream(a.split("\\r?\\n"))
                .map(String::trim)
                .filter(s -> !s.isBlank())
                .collect(Collectors.toList());

        List<String> bullets = new ArrayList<>();
        for (String line : lines) {
            String bullet = extractBulletContent(line);
            if (bullet == null || bullet.isBlank()) {
                continue;
            }

            bullet = shortenToWords(bullet, 12);
            if (!bullet.isBlank()) {
                bullets.add("- " + bullet);
            }

            if (bullets.size() >= MAX_BULLETS) {
                break;
            }
        }

        if (bullets.size() < MIN_BULLETS) {
            return fallbackVagueHint(keywords);
        }

        String out = String.join("\n", bullets);
        return truncate(out, MAX_REPLY_CHARS);
    }

    private boolean containsAnswerLeak(String lower) {
        return lower.contains("đáp án")
                || lower.contains("correct answer")
                || lower.contains("chọn đáp án")
                || lower.contains("choose option")
                || lower.contains("đáp án đúng")
                || lower.contains("option a")
                || lower.contains("option b")
                || lower.contains("option c")
                || lower.contains("option d")
                || lower.contains("a)")
                || lower.contains("b)")
                || lower.contains("c)")
                || lower.contains("d)");
    }

    private boolean containsTooDetailedPattern(String answer, String lower) {
        return answer.length() > MAX_REPLY_CHARS * 2
                || lower.contains("bước 1")
                || lower.contains("step 1")
                || lower.contains("đầu tiên")
                || lower.contains("sau đó")
                || lower.contains("ví dụ")
                || lower.contains("example")
                || lower.contains("công thức")
                || lower.contains("formula")
                || lower.contains("code")
                || lower.contains("implementation")
                || lower.contains("hoạt động như sau")
                || lower.contains("quá trình")
                || lower.contains("cơ chế")
                || lower.contains("chi tiết")
                || lower.contains("cụ thể")
                || lower.contains("định nghĩa")
                || lower.contains("là một")
                || lower.contains("là cấu trúc")
                || lower.contains("được sử dụng để");
    }

    private boolean matchesOutOfScopeReply(String lower) {
        return lower.equals(OUT_OF_SCOPE_MESSAGE.toLowerCase(Locale.ROOT))
                || lower.contains("không nằm trong tài liệu hiện tại")
                || lower.contains("không thể hỗ trợ");
    }

    private String extractBulletContent(String line) {
        if (line.startsWith("- ")) {
            return line.substring(2).trim();
        }
        if (line.startsWith("* ")) {
            return line.substring(2).trim();
        }
        if (line.startsWith("•")) {
            return line.substring(1).trim();
        }
        return null;
    }

    private String fallbackVagueHint(String keywords) {
        String[] parts = normalizeSpaces(keywords).split("\\s+");
        String k1 = parts.length > 0 ? parts[0] : "khái niệm";
        String k2 = parts.length > 1 ? parts[1] : "ngữ cảnh";

        return String.join("\n",
                "- Liên quan đến bản chất và vai trò của " + k1,
                "- Thường gắn với cách dữ liệu hoặc logic được tổ chức",
                "- Có thể xuất hiện cùng các khái niệm gần với " + k2,
                "- Nên nhớ mục đích sử dụng hơn là chi tiết triển khai",
                "- Gắn với ngữ cảnh sử dụng trong chương trình"
        );
    }

    private String normalizeBullets(String input) {
        String x = input.replace("\r\n", "\n");

        x = x.replaceAll("(?m)^\\s*\\d+\\)\\s*", "- ");
        x = x.replaceAll("(?m)^\\s*\\d+\\.\\s*", "- ");
        x = x.replaceAll("(?m)^\\s*\\*\\s+", "- ");
        x = x.replaceAll("(?m)^\\s*•\\s+", "- ");
        x = x.replaceAll("(?m)^\\s*-\\s*", "- ");

        return x.trim();
    }

    private String shortenToWords(String text, int maxWords) {
        String cleaned = normalizeSpaces(text)
                .replaceAll("[,;:.!?]+$", "");

        String[] words = cleaned.split(" ");
        if (words.length <= maxWords) {
            return cleaned;
        }

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < maxWords; i++) {
            if (i > 0) {
                sb.append(" ");
            }
            sb.append(words[i]);
        }
        return sb.toString();
    }

    // ================= DTO MAPPER =================

    private ChatMessageResponse toMessageResponse(ChatMessage message) {
        ChatMessageResponse response = new ChatMessageResponse();
        response.setId(message.getId());
        response.setSender(message.getSender());
        response.setContent(message.getContent());
        response.setCreatedAt(message.getCreatedAt());
        return response;
    }

    // ================= UTIL =================

    private String normalize(String value) {
        return Normalizer.normalize(safe(value), Normalizer.Form.NFKC)
                .toLowerCase(Locale.ROOT);
    }

    private String normalizeSpaces(String value) {
        return safe(value).replaceAll("\\s+", " ").trim();
    }

    private String truncate(String value, int max) {
        if (value == null || value.length() <= max) {
            return value;
        }
        return value.substring(0, max) + "...";
    }

    private String safe(String value) {
        return value == null ? "" : value;
    }

    private ResponseStatusException badRequest(String message) {
        return new ResponseStatusException(HttpStatus.BAD_REQUEST, message);
    }

    private ResponseStatusException unauthorized(String message) {
        return new ResponseStatusException(HttpStatus.UNAUTHORIZED, message);
    }

    private ResponseStatusException forbidden(String message) {
        return new ResponseStatusException(HttpStatus.FORBIDDEN, message);
    }

    private ResponseStatusException notFound(String message) {
        return new ResponseStatusException(HttpStatus.NOT_FOUND, message);
    }
}