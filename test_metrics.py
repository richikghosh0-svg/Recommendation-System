from metrics import precision_at_k, recall_at_k, ndcg_at_k

recommended = ["A", "B", "C", "D", "E"]
relevant = {"A", "C", "F"}

print(precision_at_k(recommended, relevant, k=5))  # expect 0.4
print(recall_at_k(recommended, relevant, k=5))     # expect 0.667
print(ndcg_at_k(recommended, relevant, k=5))       # expect about 0.70