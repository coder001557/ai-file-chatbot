import pandas as pd

def read_csv(uploaded_file):

    df = pd.read_csv(uploaded_file)

    text = df.to_string(index=False)

    return text, df