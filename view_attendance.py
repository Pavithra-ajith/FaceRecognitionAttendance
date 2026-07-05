import pandas as pd

df = pd.read_csv("attendance/attendance.csv")
print(df.to_markdown(index=False))