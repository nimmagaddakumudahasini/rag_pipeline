from src.components.query_engine import get_query_engine
from src.evaluation.ragas_evaluator import run_ragas_evaluation

def main():
    print("Initializing the RAG query engine....")
    query_engine = get_query_engine()

    print("Executing RAGAS evalution pipeline....")
    run_ragas_evaluation(query_engine=query_engine)
    

if __name__ == "__main__":
    main()