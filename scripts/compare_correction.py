if __name__ == "__main__":
    # Example usage
    dataset = "example_dataset"

    for disease in ['CD', 'UC']:
        for correction in ['uncorrected', 'combat_corrected']:
            print(f"Consensus modelling for {dataset} | {disease} | correction: {correction}")
            # batch vae is always given the uncorrected data, as it is a batch correction model