from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    ContextPrecision,
    ContextRecall,
)
from models import llm, embedding
from Problem_statement1 import get_vector_store, output  # Import your existing RAG pipeline

# 1. Wrap your existing Gemini LLM & Embeddings for RAGAS
evaluator_llm = LangchainLLMWrapper(llm)
evaluator_embeddings = LangchainEmbeddingsWrapper(embedding)

# 2. Load your indexed YouTube video retriever
video_id = "IMSYKloMFrE"
vector_store = get_vector_store(video_id)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# 3. Create a small "Golden Test Set" (Questions + Expected Ground Truth Answers)
test_questions = [
    "What analogy do Anthropic engineers use for the AI model, agent, and skills?",
    "What is the main file inside a skill folder?",
    "How many AI platforms have adopted the open standard for skills?",
]

ground_truths = [
    "They compare the AI model to a computer chip, the agent to the operating system, and skills to the apps installed on top.",
    "The main file is a markdown file called skill.md, which contains the name and description of the skill at the top.",
    "Over 70 AI platforms, including ChatGPT, Cursor, and GitHub Copilot, have adopted the format.",
]

# 4. Run your RAG pipeline on each test question and collect inputs/outputs
samples = []
for question, reference in zip(test_questions, ground_truths):
    retrieved_docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in retrieved_docs]  # Must be list[str]
    generated_answer = output.invoke(question)

    samples.append(
        SingleTurnSample(
            user_input=question,
            retrieved_contexts=contexts,
            response=generated_answer,
            reference=reference,
        )
    )

eval_dataset = EvaluationDataset(samples=samples)

# 5. Run RAGAS Evaluation
results = evaluate(
    dataset=eval_dataset,
    metrics=[
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ContextPrecision(llm=evaluator_llm),
        ContextRecall(llm=evaluator_llm),
    ],
)

# Print overall scores & per-question breakdown
print("\n=== RAGAS EVALUATION SCORES ===")
print(results)
df = results.to_pandas()
print(df[["user_input", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]])
