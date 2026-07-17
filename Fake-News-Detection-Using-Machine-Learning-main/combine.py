import pandas as pd

true = pd.read_csv('data/raw/true.csv')
fake = pd.read_csv('data/raw/fake.csv')

true['label'] = 0
fake['label'] = 1

df = pd.concat([true, fake], ignore_index=True)
df = df.sample(frac=1, random_state=42)

df.to_csv('data/raw/train.csv', index=False)
print("✅ train.csv created successfully!")
print(f"Total records: {len(df)}")
print(f"Real: {len(df[df['label']==0])}")
print(f"Fake: {len(df[df['label']==1])}")