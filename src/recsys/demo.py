from recsys.similarity import Item, build_item_vectors, recommend


def main() -> None:
    items = [
        Item("post_001", {"python": 3, "ml": 2, "web": 0, "philosophy": 1}),
        Item("post_002", {"python": 2, "ml": 3, "web": 1, "philosophy": 0}),
        Item("post_003", {"python": 0, "ml": 0, "web": 4, "philosophy": 1}),
        Item("post_004", {"python": 1, "ml": 0, "web": 3, "philosophy": 0}),
        Item("post_005", {"python": 0, "ml": 2, "web": 0, "philosophy": 4}),
    ]

    vectors = build_item_vectors(items, normalize=True)
    target = "post_001"
    recs = recommend(target, vectors, top_n=3)

    print(f"Target: {target}")
    for item_id, score in recs:
        print(f"  {item_id}  score={score:.4f}")


if __name__ == "__main__":
    main()
