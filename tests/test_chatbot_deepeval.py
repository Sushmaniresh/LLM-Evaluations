"""DeepEval checks for the support chatbot in notebook 03, run with pytest."""
import pytest
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

KNOWLEDGE_BASE = [
    "Refunds: customers can request a full refund within 30 days of purchase from the Billing page.",
    "Password reset: click 'Forgot password' on the login page; the reset link expires after 1 hour.",
    "Pricing: the Basic plan costs $10 per month and the Pro plan costs $25 per month.",
    "Support hours: live chat is available Monday to Friday, 9 AM to 6 PM Eastern Time.",
    "Data export: Pro users can export all their data as CSV from Settings > Export.",
]
client = OpenAI()


def retrieve(question, k=2):
    words = {w.strip("?.,!").lower() for w in question.split() if len(w) > 3}
    return sorted(KNOWLEDGE_BASE, key=lambda d: -sum(w in d.lower() for w in words))[:k]


def chatbot(question):
    context = retrieve(question)
    prompt = (
        "You are a support assistant. Answer in one or two sentences using ONLY the context. "
        "If the context does not contain the answer, say you don't know.\n\n"
        "Context:\n" + "\n".join(f"- {c}" for c in context) + f"\n\nQuestion: {question}"
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0, messages=[{"role": "user", "content": prompt}]
    )
    return resp.choices[0].message.content, context


QUESTIONS = [
    "How long do I have to get a refund?",
    "When is live chat available?",
    "How much is the Basic plan?",
]


@pytest.mark.parametrize("question", QUESTIONS)
def test_chatbot(question):
    answer, context = chatbot(question)
    test_case = LLMTestCase(input=question, actual_output=answer, retrieval_context=context)
    assert_test(
        test_case,
        [
            AnswerRelevancyMetric(threshold=0.7, model="gpt-4o"),
            FaithfulnessMetric(threshold=0.8, model="gpt-4o"),
        ],
    )
