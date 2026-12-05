# this is how the evaluation with ragas works in this project
# first as the question is asked to the query engine, it collects the answer, question and the context that is provided to it
import time
import os
import pandas as pd
from llama_index.core import Settings
from ragas.llms import LangchainLLMWrapper
## llm factory will create the model as a judge internally in a way that ragas expects it, internally it knows how to create the model as a client and use it
from ragas.embeddings import LangchainEmbeddingsWrapper
from datasets import Dataset, load_from_disk # this is a hugging face dataset datatype which is what Ragas expects
from ragas.metrics import Faithfulness, AnswerRelevancy, LLMContextPrecisionWithoutReference
from ragas import evaluate
from langchain_community.embeddings import HuggingFaceEmbeddings ## used to create the hg model for passing it to the answer relevancy metric
from ragas.run_config import RunConfig
from src.evaluation.rotating_model import ContinuousRotatingModel
from dotenv import load_dotenv
load_dotenv()
# faithfulness - is the answer supported by context
# answer relevance - does the reponse answer the user's question
# context precision - were the contexts provided useful
# context recall - did the retriever provide enough context
TOPK_FOR_EVAL = 8
MAX_CHARS = 1500

def run_ragas_evaluation(query_engine, questions_path="eval_data/eval_questions.txt", output_path="reports/ragas_metrics_latest.csv", cache_path="cache/dataset_for_ragas"):
    dataset = None
    if not os.path.exists(questions_path):
        raise FileNotFoundError(f"Evaluation questions not found at {questions_path}")

    # this is just putting the questions in a list
    eval_questions = []
    with open(questions_path, "r") as file:
        for line in file:
            item = line.strip()
            if item:
                eval_questions.append(item)

    
    
    responses = []
    retrieved_contexts = []

    if os.path.exists(cache_path):
        print(f"Found cached gererations at {cache_path}, skipping the query engine generation phase.\n")
        dataset = load_from_disk(cache_path)

        if dataset["user_input"] != eval_questions:
            print("The cached questions donot match the current dataset of eval questions...\n")
            dataset = None


    if dataset is None:
        print(f"Running Evaluation on {len(eval_questions)} questions using Query Engine....\n")
        
        num_req = 1
        max_req = 4
        sleep_duration = 80
    
        # the response from a request to a llamaindex query engine has different parts
        # this contains the source_nodes - this contains the text that is extracted from the index to answer the question, similarity scores, and document mapping
        # response - this is the final text string that recieved from the LLM
        # metadata - this contains the dictionary of extra data tracking information or attributes related to the processed nodes
        for question in eval_questions:
    
            if num_req == max_req:
                print(f"The requests have reached a max limit of {max_req}. Will sleep for {sleep_duration}")
                time.sleep(sleep_duration)
                num_req = 0
    
            response_obj = query_engine.query(question)
            responses.append(str(response_obj))
            # these nodes here are the retrieved chunks from the sources
            contexts = [node.node.get_content()[:MAX_CHARS] for node in response_obj.source_nodes[:TOPK_FOR_EVAL]]
            retrieved_contexts.append(contexts)
            num_req += 1
    
        data = {
            "response" : responses,
            "user_input" : eval_questions,
            "retrieved_contexts" : retrieved_contexts
        }
    
        dataset = Dataset.from_dict(data)
        os.makedirs(cache_path, exist_ok=True)
        dataset.save_to_disk(cache_path)
        print(f"Data successfully cached to {cache_path}")


    # now creating the llm judge to evaluate the responses
    eval_api_keys = [
        os.getenv("GEMINI_EVAL_KEY_1"),
        os.getenv("GEMINI_EVAL_KEY_2"),
        os.getenv("GEMINI_EVAL_KEY_3")
    ]

    rotating_gemini_model = ContinuousRotatingModel(api_keys=eval_api_keys)
    
    evaluator_llm = LangchainLLMWrapper(rotating_gemini_model)

    hg_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    embedding_model = LangchainEmbeddingsWrapper(hg_model)


    print("Testing evaluator...")
    response = rotating_gemini_model.invoke("Say Hello")
    print(response.content)


    print("Scoring metrics now... using ragas")

    faithfullness_m = (Faithfulness(llm=evaluator_llm))
    context_precision_m = (LLMContextPrecisionWithoutReference(llm=evaluator_llm))
    answer_relevancy_m = (AnswerRelevancy(llm=evaluator_llm, embeddings=embedding_model, strictness=2))

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfullness_m,
            context_precision_m,
            answer_relevancy_m
        ],
        run_config=RunConfig(max_workers=1)
    )

    df = result.to_pandas()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Evaluation Report is successfully saved to {output_path}")
    return df
