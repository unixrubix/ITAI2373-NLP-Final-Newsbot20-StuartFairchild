import networkx as nx
class EntityRelationshipMapper:
    def __init__(self):
        import spacy
        self.nlp=spacy.load('en_core_web_sm'); self.graph=nx.Graph()
    def extract_entities(self,article_text):
        return [{'text':e.text,'label':e.label_} for e in self.nlp(article_text).ents]
    def extract_relationships(self,article_text):
        from itertools import combinations
        return [{'source':a,'target':b,'relation':'sentence co-occurrence'} for s in self.nlp(article_text).sents for a,b in combinations(sorted(set(e.text for e in s.ents)),2)]
    def build_knowledge_graph(self,articles):
        self.graph=nx.Graph()
        for a in articles:
            for e in self.extract_entities(a): self.graph.add_node(e['text'],label=e['label'])
            for r in self.extract_relationships(a):
                u,v=r['source'],r['target']; self.graph.add_edge(u,v,weight=self.graph.get_edge_data(u,v,{}).get('weight',0)+1)
        return self.graph
    def find_entity_connections(self,entity1,entity2):
        try: return nx.shortest_path(self.graph,entity1,entity2)
        except (nx.NetworkXNoPath,nx.NodeNotFound): return []
