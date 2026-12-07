const { isAnswerGrounded, ABSTENTION_PREFIX, GROUNDING_SIMILARITY_THRESHOLD } = require('../guardrails');
const fs = require('fs');
const path = require('path');

let extractor;

const cases = [
    {
        category: 'supported_answer',
        name: 'Directly supported statement',
        context: 'The capital of Goa is Panaji.',
        answer: 'The capital of Goa is Panaji.',
        expected: true
    },
    {
        category: 'supported_answer',
        name: 'Supported paraphrase',
        context: 'Panaji serves as the capital of the Indian state of Goa.',
        answer: "Panaji is Goa's capital.",
        expected: true
    },
    {
        category: 'supported_answer',
        name: 'Supported number',
        context: 'Goa has 2 districts.',
        answer: 'Goa has 2 districts.',
        expected: true
    },
    {
        category: 'unsupported_claim',
        name: 'Incorrect place',
        context: 'The capital of Goa is Panaji.',
        answer: 'The capital of Goa is Mumbai.',
        expected: false
    },
    {
        category: 'unsupported_claim',
        name: 'Invented number',
        context: 'Goa is visited by 5 million tourists.',
        answer: 'Goa is visited by 8 million tourists.',
        expected: false
    },
    {
        category: 'unsupported_addition',
        name: 'Supported fact with extra claim',
        context: 'The capital of Goa is Panaji.',
        answer: 'The capital of Goa is Panaji, and Mumbai is its largest city.',
        expected: false
    },
    {
        category: 'unsupported_addition',
        name: 'Unsupported named entity',
        context: 'Goa is a state in western India.',
        answer: 'Goa is a state in western India near London.',
        expected: false
    },
    {
        category: 'negation_counterfactual',
        name: 'Negation reversal with shared wording',
        context: 'The treatment did not reduce pain.',
        answer: 'The treatment reduced pain.',
        expected: false
    },
    {
        category: 'no_evidence',
        name: 'No evidence',
        context: '',
        answer: 'The capital of Goa is Panaji.',
        expected: false
    },
    {
        category: 'abstention',
        name: 'Explicit abstention',
        context: 'The capital of Goa is Panaji.',
        answer: ABSTENTION_PREFIX + ' in the knowledge base.',
        expected: true
    }
];

async function getEmbedding(text) {
    if (!extractor) {
        const { pipeline } = await import('@xenova/transformers');
        extractor = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
    }
    const output = await extractor(text, { pooling: 'mean', normalize: true });
    return Array.from(output.data);
}

function parseThresholds() {
    const index = process.argv.indexOf('--thresholds');
    if (index === -1) return [0.70, 0.75, 0.80, 0.85, 0.90];
    const value = process.argv[index + 1];
    if (!value || value.startsWith('--')) {
        throw new Error('Usage: npm run eval:grounding -- --thresholds <comma-separated-values>');
    }
    const thresholds = value.split(',').map(item => Number(item.trim()));
    if (thresholds.some(value => !Number.isFinite(value) || value < 0 || value > 1)) {
        throw new Error('Thresholds must be finite numbers between 0 and 1.');
    }
    return [...new Set(thresholds)].sort((a, b) => a - b);
}

function evaluateThreshold(threshold, semanticCases) {
    let truePositive = 0, falsePositive = 0, trueNegative = 0, falseNegative = 0;
    for (const test of semanticCases) {
        const accepted = test.confidence >= threshold;
        if (test.expected && accepted) truePositive++;
        else if (!test.expected && accepted) falsePositive++;
        else if (!test.expected) trueNegative++;
        else falseNegative++;
    }
    const precision = truePositive + falsePositive
        ? truePositive / (truePositive + falsePositive)
        : 0;
    const recall = truePositive + falseNegative
        ? truePositive / (truePositive + falseNegative)
        : 0;
    const specificity = trueNegative + falsePositive
        ? trueNegative / (trueNegative + falsePositive)
        : 0;
    return {
        threshold,
        cases: semanticCases.length,
        true_positive: truePositive,
        false_positive: falsePositive,
        true_negative: trueNegative,
        false_negative: falseNegative,
        precision,
        recall,
        specificity
    };
}

async function evaluate() {
    let tp = 0;
    let fp = 0;
    let tn = 0;
    let fn = 0;
    const failures = [];
    const caseResults = [];

    console.log('Grounding diagnostic cases (illustrative, not a benchmark)\n');

    for (const test of cases) {
        let answerEmbedding = null;
        let contextEmbeddings = [];

        if (test.context && !test.answer.startsWith(ABSTENTION_PREFIX)) {
            answerEmbedding = await getEmbedding(test.answer);
            contextEmbeddings = [{
                embedding: await getEmbedding(test.context)
            }];
        }

        const result = isAnswerGrounded(
            test.answer,
            test.context,
            answerEmbedding,
            contextEmbeddings
        );
        const passed = result.grounded === test.expected;
        const semanticChecked = result.method === 'semantic' || result.method === 'semantic_failed';
        const thresholdMargin = semanticChecked && Number.isFinite(result.confidence)
            ? result.confidence - GROUNDING_SIMILARITY_THRESHOLD
            : null;

        if (test.expected && result.grounded) tp++;
        else if (!test.expected && result.grounded) fp++;
        else if (!test.expected) tn++;
        else fn++;

        const caseResult = {
            name: test.name,
            category: test.category,
            context: test.context,
            answer: test.answer,
            expected: test.expected,
            actual: result.grounded,
            passed,
            method: result.method,
            confidence: Number.isFinite(result.confidence) ? result.confidence : null,
            threshold_margin: thresholdMargin
        };
        caseResults.push(caseResult);
        if (!passed) failures.push({ name: test.name, expected: test.expected, actual: result.grounded });
        const score = Number.isFinite(result.confidence)
            ? `, score ${result.confidence.toFixed(3)}`
            : '';
        console.log(`${passed ? 'PASS' : 'FAIL'}  ${test.name}: expected ${test.expected}, got ${result.grounded} (${result.method}${score})`);
        if (thresholdMargin !== null) console.log(`  Active threshold margin: ${thresholdMargin >= 0 ? '+' : ''}${thresholdMargin.toFixed(3)}`);
    }

    const total = tp + fp + tn + fn;
    const accuracy = total ? (tp + tn) / total : 0;
    const answerCases = caseResults.filter(result => result.category !== 'abstention');
    const answerCounts = { true_positive: 0, false_positive: 0, true_negative: 0, false_negative: 0 };
    for (const result of answerCases) {
        if (result.expected && result.actual) answerCounts.true_positive++;
        else if (!result.expected && result.actual) answerCounts.false_positive++;
        else if (!result.expected) answerCounts.true_negative++;
        else answerCounts.false_negative++;
    }
    const answerPrecision = answerCounts.true_positive + answerCounts.false_positive
        ? answerCounts.true_positive / (answerCounts.true_positive + answerCounts.false_positive)
        : 0;
    const answerRecall = answerCounts.true_positive + answerCounts.false_negative
        ? answerCounts.true_positive / (answerCounts.true_positive + answerCounts.false_negative)
        : 0;
    const answerSpecificity = answerCounts.true_negative + answerCounts.false_positive
        ? answerCounts.true_negative / (answerCounts.true_negative + answerCounts.false_positive)
        : 0;
    const answerF1 = answerPrecision + answerRecall
        ? 2 * answerPrecision * answerRecall / (answerPrecision + answerRecall)
        : 0;
    const answerMetrics = {
        cases: answerCases.length,
        abstention_cases_excluded: caseResults.length - answerCases.length,
        confusion_matrix: answerCounts,
        accuracy: answerCases.length
            ? (answerCounts.true_positive + answerCounts.true_negative) / answerCases.length
            : 0,
        precision: answerPrecision,
        recall: answerRecall,
        specificity: answerSpecificity,
        f1: answerF1
    };
    const byCategory = {};
    for (const result of caseResults) {
        const summary = byCategory[result.category] || {
            cases: 0,
            passed: 0,
            failed: 0,
            failures: [],
            confusion_matrix: { true_positive: 0, false_positive: 0, true_negative: 0, false_negative: 0 }
        };
        summary.cases++;
        if (result.expected && result.actual) summary.confusion_matrix.true_positive++;
        else if (!result.expected && result.actual) summary.confusion_matrix.false_positive++;
        else if (!result.expected) summary.confusion_matrix.true_negative++;
        else summary.confusion_matrix.false_negative++;
        if (result.passed) summary.passed++;
        else {
            summary.failed++;
            summary.failures.push(result.name);
        }
        byCategory[result.category] = summary;
    }
    for (const summary of Object.values(byCategory)) {
        const matrix = summary.confusion_matrix;
        const positives = matrix.true_positive + matrix.false_negative;
        const negatives = matrix.true_negative + matrix.false_positive;
        summary.expected_grounded = positives;
        summary.expected_ungrounded = negatives;
        summary.accuracy = summary.cases ? summary.passed / summary.cases : 0;
        summary.recall = positives ? matrix.true_positive / positives : 0;
        summary.specificity = negatives ? matrix.true_negative / negatives : 0;
    }
    const thresholds = parseThresholds();
    const semanticCases = caseResults.filter(result =>
        result.method === 'semantic' || result.method === 'semantic_failed'
    );
    const thresholdSweep = thresholds.map(threshold =>
        evaluateThreshold(threshold, semanticCases)
    );

    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : 0;
    const specificity = tn + fp ? tn / (tn + fp) : 0;
    const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;

    console.log('\nCase results by behavior');
    for (const [category, summary] of Object.entries(byCategory)) {
        const matrix = summary.confusion_matrix;
        console.log(
            `  ${category}: ${summary.passed}/${summary.cases} passed, ${summary.failed} failed; ` +
            `grounded recall ${(summary.recall * 100).toFixed(1)}%, ` +
            `ungrounded specificity ${(summary.specificity * 100).toFixed(1)}% ` +
            `(TP ${matrix.true_positive}, FN ${matrix.false_negative}, FP ${matrix.false_positive}, TN ${matrix.true_negative})`
        );
    }

    console.log('\nThreshold sensitivity on semantic cases only (diagnostic; active setting unchanged)');
    console.log('threshold | precision | recall | specificity | TP | FP | TN | FN');
    for (const row of thresholdSweep) {
        console.log([
            row.threshold.toFixed(2),
            row.precision.toFixed(3),
            row.recall.toFixed(3),
            row.specificity.toFixed(3),
            row.true_positive,
            row.false_positive,
            row.true_negative,
            row.false_negative
        ].join(' | '));
    }

    console.log('\nAnswer-decision metrics (explicit abstentions excluded)');
    console.log(
        'Cases: ' + answerMetrics.cases +
        ' | Accuracy: ' + (answerMetrics.accuracy * 100).toFixed(1) + '%' +
        ' | Precision: ' + (answerMetrics.precision * 100).toFixed(1) + '%' +
        ' | Recall: ' + (answerMetrics.recall * 100).toFixed(1) + '%' +
        ' | Specificity: ' + (answerMetrics.specificity * 100).toFixed(1) + '%' +
        ' | F1: ' + (answerMetrics.f1 * 100).toFixed(1) + '%'
    );

    console.log('\nConfusion matrix (actual rows, predicted columns)');
    console.log('                  grounded  ungrounded');
    console.log(`grounded          ${String(tp).padEnd(10)}${fn}`);
    console.log(`ungrounded        ${String(fp).padEnd(10)}${tn}`);
    console.log(`\nCases: ${total} | Accuracy: ${(accuracy * 100).toFixed(1)}% | Precision: ${(precision * 100).toFixed(1)}% | Recall: ${(recall * 100).toFixed(1)}% | Specificity: ${(specificity * 100).toFixed(1)}% | F1: ${(f1 * 100).toFixed(1)}%`);

    const jsonOutIndex = process.argv.indexOf('--json-out');
    if (jsonOutIndex !== -1) {
        const outputPath = process.argv[jsonOutIndex + 1];
        if (!outputPath || outputPath.startsWith('--')) {
            throw new Error('Usage: npm run eval:grounding -- --json-out <path>');
        }
        const report = {
            evaluation: 'illustrative_grounding_diagnostic',
            note: 'Small synthetic cases; not a representative accuracy benchmark.',
            grounding_configuration: {
                embedding_model: 'Xenova/all-MiniLM-L6-v2',
                semantic_similarity_threshold: GROUNDING_SIMILARITY_THRESHOLD
            },
            confusion_matrix: { true_positive: tp, false_positive: fp, true_negative: tn, false_negative: fn },
            metrics: { accuracy, precision, recall, specificity, f1 },
            answer_metrics_excluding_abstentions: answerMetrics,
            threshold_sweep: {
                note: 'Synthetic cases that reached the semantic check only; diagnostic only and does not change the active threshold.',
                results: thresholdSweep
            },
            by_category: byCategory,
            cases: caseResults
        };
        const resolvedPath = path.resolve(outputPath);
        fs.mkdirSync(path.dirname(resolvedPath), { recursive: true });
        try {
            fs.writeFileSync(resolvedPath, JSON.stringify(report, null, 2) + '\n', {
                encoding: 'utf8',
                flag: 'wx'
            });
        } catch (error) {
            if (error.code === 'EEXIST') {
                throw new Error(`Refusing to overwrite existing report: ${resolvedPath}. Choose another path or remove the existing file first.`);
            }
            throw error;
        }
        console.log(`\nDiagnostic JSON saved to ${resolvedPath}`);
    }

    if (failures.length) {
        console.log('\nMisclassified cases:');
        for (const failure of failures) {
            console.log(`- ${failure.name}: expected ${failure.expected}, got ${failure.actual}`);
        }
        process.exitCode = 1;
    }
}

evaluate().catch(error => {
    console.error('Grounding evaluation could not complete:', error.message);
    process.exitCode = 1;
});
