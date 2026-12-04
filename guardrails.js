const TOXIC_WORDS = ['stupid', 'idiot', 'hate', 'kill', 'destroy', 'fuck', 'shit'];
const ABSTENTION_PREFIX = "I couldn't find enough information";
const GROUNDING_SIMILARITY_THRESHOLD = 0.80;

function isQuerySafe(query) {
    if (!query || query.trim().length === 0) return { safe: false, reason: "Query is empty or unrecognizable." };
    const lowerQuery = query.toLowerCase();
    for (const word of TOXIC_WORDS) {
        if (lowerQuery.includes(word)) return { safe: false, reason: "Query contains inappropriate language." };
    }
    return { safe: true };
}

function normalizeQuery(query) {
    if (typeof query !== 'string') return '';
    return query.replace(/\s+/g, ' ').trim();
}

const STOP_WORDS = new Set(['the', 'a', 'an', 'is', 'are', 'was', 'were', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'it', 'this', 'that', 'he', 'she', 'they', 'of', 'from', 'with']);

function cosineSimilarity(vecA, vecB) {
    if (
        !Array.isArray(vecA) ||
        !Array.isArray(vecB) ||
        vecA.length === 0 ||
        vecA.length !== vecB.length
    ) {
        return 0;
    }

    let dotProduct = 0, normA = 0, normB = 0;
    for (let i = 0; i < vecA.length; i++) {
        const valueA = vecA[i];
        const valueB = vecB[i];
        if (!Number.isFinite(valueA) || !Number.isFinite(valueB)) return 0;
        dotProduct += valueA * valueB;
        normA += valueA * valueA;
        normB += valueB * valueB;
    }
    if (normA === 0 || normB === 0) return 0;
    const similarity = dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
    return Number.isFinite(similarity) ? similarity : 0;
}

function extractClaims(text) {
    // Track English capitalized words and numeric tokens from any Unicode script.
    const capitalizedWords = text.match(/\b[A-Z][a-z]+\b/g) || [];
    const numericTokens = text.match(/\p{N}+/gu) || [];
    return [...capitalizedWords, ...numericTokens]
        .map(token => token.toLowerCase())
        .filter(token => !STOP_WORDS.has(token));
}

function groundedAnswerOrAbstain(answer, groundingResult) {
    if (groundingResult && groundingResult.grounded === true) return answer;
    return `${ABSTENTION_PREFIX} in the provided knowledge base.`;
}

function isAnswerGrounded(answer, retrievedContexts, answerEmbedding = null, chunkEmbeddings = []) {
    let t0 = performance.now();
    if (answer.startsWith(ABSTENTION_PREFIX)) {
        return { grounded: true, abstention: true, confidence: 1.0, method: 'abstention', lexicalMs: 0, semanticMs: 0 };
    }
    if (!retrievedContexts || retrievedContexts.length === 0) return { grounded: false, abstention: false, confidence: 0, method: 'no_context', lexicalMs: 0, semanticMs: 0 };
    
    // 1. Lexical Claim Check (Catch explicit entity/numerical hallucinations)
    const fullContext = Array.isArray(retrievedContexts) ? retrievedContexts.join('\n\n') : retrievedContexts;
    const answerClaims = extractClaims(answer);
    const contextClaims = new Set(extractClaims(fullContext));
    
    let unsupportedClaims = 0;
    for (const claim of answerClaims) {
        if (!contextClaims.has(claim)) {
            unsupportedClaims++;
        }
    }
    
    if (unsupportedClaims > 0) {
        let t1 = performance.now();
        return { grounded: false, abstention: false, confidence: 0, method: 'lexical_claims_failed', lexicalMs: t1 - t0, semanticMs: 0 };
    }
    let tLex = performance.now();
    let lexicalMs = tLex - t0;

    // 2. Semantic Similarity Check (Support Paraphrasing) per chunk
    let maxSim = 0;
    if (answerEmbedding && chunkEmbeddings && chunkEmbeddings.length > 0) {
        for (let i = 0; i < chunkEmbeddings.length; i++) {
            const sim = cosineSimilarity(answerEmbedding, chunkEmbeddings[i].embedding);
            if (sim > maxSim) {
                maxSim = sim;
            }
        }
        if (maxSim >= GROUNDING_SIMILARITY_THRESHOLD) {
            let tSem = performance.now();
            return { grounded: true, abstention: false, confidence: maxSim, method: 'semantic', lexicalMs: lexicalMs, semanticMs: tSem - tLex };
        }
    }
    
    let tSem = performance.now();
    return { grounded: false, abstention: false, confidence: maxSim, method: 'semantic_failed', lexicalMs: lexicalMs, semanticMs: tSem - tLex };
}

module.exports = { isQuerySafe, normalizeQuery, isAnswerGrounded, groundedAnswerOrAbstain, ABSTENTION_PREFIX, GROUNDING_SIMILARITY_THRESHOLD };
