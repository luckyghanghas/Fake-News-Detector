from .classifier import build_sample_prediction


def main():
    result = build_sample_prediction()

    print("Fake News Detector")
    print("=" * 18)
    print(f"Prediction: {result['label'].upper()}")
    print(f"Confidence: {result['confidence']}%")
    print(f"Processed Tokens: {', '.join(result['tokens_used'])}")


if __name__ == "__main__":
    main()
