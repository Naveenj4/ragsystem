try:
    import sentence_transformers
    import faiss
    import pydantic
    import openai
    import streamlit
    print("ALL_OK")
except ImportError as e:
    print(f"MISSING: {e}")
except Exception as e:
    print(f"ERROR: {e}")
