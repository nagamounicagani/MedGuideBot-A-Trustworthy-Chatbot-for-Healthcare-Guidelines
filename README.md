Recent advances in conversational AI have enabled chatbots capable of answering complex
questions; however, in healthcare settings, such systems frequently suffer from hallucinations,
lack of transparency, and unreliable sourcing. These limitations make purely generative models
unsuitable for providing medical information. This project proposes the development of a
healthcare guidelines chatbot grounded in Retrieval-Augmented Generation (RAG). Instead of
generating answers solely from a pretrained language model, the system retrieves relevant
passages from authoritative healthcare guidelines and constructs responses strictly from those
sources. Each answer will include explicit citations and confidence indicators, improving
explainability and trust. The objective is to evaluate whether retrieval based statistical learning
methods can significantly improve factual accuracy and reduce hallucinations compared to LLM
only chatbot systems, while maintaining usability and interpretability.
Data Sources and Data Collection Plan
The chatbot will be built using publicly available, authoritative healthcare guideline documents,
ensuring reliability and ethical compliance.

Primary data sources include:  
• Guidelines published by the World Health Organization  
• Clinical guidance from the Centres for Disease Control and Prevention  
• Evidence-based care pathways from the National Institute for Health and Care
Excellence  
• Supplementary explanations from NIH / MedlinePlus  

Documents will be collected directly from official websites in PDF and HTML formats. Text will
be extracted, cleaned, and segmented into overlapping chunks (200–500 tokens). Each chunk
will be tagged with metadata such as source organization, guideline title, and section heading.
No private or patient-level data will be used.

Questions and Statistical Learning Methods
1. Does retrieval-augmented learning reduce hallucinations compared to LLM-only chatbots?
Baseline LLM vs RAG system comparison, error rate analysis, faithfulness scoring.
2. How does text chunk size influence retrieval accuracy and response quality?
Precision evaluation across multiple chunking strategies; descriptive statistical analysis.
3. Which similarity-based representation works best for healthcare document retrieval?
TF-IDF as baseline, sentence embeddings, cosine similarity, nearest-neighbour search.
4. How explainable and reliable are the chatbot’s answers?
Source attribution analysis, similarity-based confidence estimation, qualitative error
categorization.
