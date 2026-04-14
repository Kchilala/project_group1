# Knowledge Graph

You can build the knowledge graph by running `python knowledge_graph.py` this will create a kg.gpickle file
Run `python knowledge_graph_evaluation.py` to calculate precision, recall, NDCG, and silhouette score

`knowledge_graph_query.py` contains helper functions to query the graph. Import `load_graph` to load the kg.gpickle 
file and `get_recommendations` to get the top N recommended songs for a given song. It scores songs using direct edges
(SIMILAR_TO, FEATURE_SIMILAR) and intermediate nodes now through shared sentiment and genre nodes