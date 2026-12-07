"""
Project: Diamond Prices Data Analysis
Dataset : Diamonds dataset (Kaggle: shivam2503/diamonds)
Goal    : Exploratory Data Analysis (EDA) + data visualization
          เพื่อทำความเข้าใจว่าปัจจัยใดส่งผลต่อราคาเพชร

วิธีใช้:
    pip install pandas numpy matplotlib seaborn scikit-learn
    python diamond_analysis.py                      # ใช้ diamonds.csv ในโฟลเดอร์เดียวกัน
    python diamond_analysis.py path/to/diamonds.csv

ผลลัพธ์: กราฟทั้งหมดจะถูกบันทึกในโฟลเดอร์ output/
"""

import sys  #ใช้รับ argument ที่ส่งเข้ามาตอนรันโปรแกรม เช่น ชื่อไฟล์ CSV
from pathlib import Path  #จัดการ path ของไฟล์/โฟลเดอร์ ว่าจะให้อยู่ไหน บันทึกไฟล์(รูปกราฟ)ในไหน

import matplotlib

matplotlib.use("Agg")  # ให้ matplotlib วาดกราฟลงใน ram โดยตรงเพื่อบันทึกภาพเป็นไฟล์ ไม่ต้องขึ้นหน้าจอ
import matplotlib.pyplot as plt
import numpy as np     # คำนวณเชิงตัวเลขและ math และจัดการ array
import pandas as pd    # MVP
import seaborn as sns

# ------------------------------------------------------------------
# 0) การตั้งค่า
# ------------------------------------------------------------------
CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("diamonds.csv")  # sys.argv เป็น list ที่เก็บ argument หรือค่าที่เราส่งให้โปรแกรมตอนสั่งรันผ่าน terminal
# โดยสำหรับข้อนี้ ตอนเราใช้งาน เราจะพิมพ์ใน terminal ว่า python diamond_analysis.py diamond.csv 
# ซึ่งก็จะได้ว่า sys.argv = ["diamond_analysis.py", "diamonds.csv"]
#Ex. file_path = Path("data") / "diamond.csv" ---> จะหมายถึงต่อ diamond.csv กับโฟลเดอร์ที่ชื่อ data
OUT_DIR = Path("output")      #ตัวแปรเส้นทางของโฟลเดอร์สำหรับเก็บผลลัพธ์ ชื่อ "output"
OUT_DIR.mkdir(exist_ok=True)  #สร้างโฟลเดอร์ output ถ้ามีอยู่แล้วก็ข้ามเลย

# ลำดับคุณภาพ (จากต่ำ -> สูง) เพื่อให้กราฟเรียงถูกต้อง
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"] # คุณภาพการเจียระไน
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]  # J แย่สุด, D ดีสุด 
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"] # ความสะอาด ใส บริสุทธิ์

sns.set_theme(style="whitegrid", context="notebook")  #ใช้ seaborn กำหนด bg ขาวและมีเส้นตาราง องค์ประกอบให้เหมาะกับการแสดงผลใน notebook

#function สำหรับ save ไฟล์ภาพเข้าโฟลเดอร์ output
def save(fig, name):                 #รับ รูปกราฟที่ต้องการบันทึก และ ชื่อของไฟล์นั้นที่ต้องการบันทึก.png
    path = OUT_DIR / name            #ต่อชื่อไฟล์ที่ได้มานี้เข้าในโฟลเดอร์ output
    fig.tight_layout()               #จัดระยะ text ต่างๆในกราฟให้ไม่เบียดหรือถูกตัดออก
    fig.savefig(path, dpi=130)       #path = ตำแหน่งและชื่อไฟล์นั้น api = ความละเอียดภาพ  คือคำสั่ง save กราฟเป็นไฟล์ภาพในชื่อ name ในโฟลเดอร์ OUT_DIR
    plt.close(fig)                   #ปิดกราฟออกจาก Matplotlib เพราะเดี๋ยวมีทำกราฟอื่นๆอีก อาจสะสมการใช้ memory โดยไม่จำเป็น
    print(f"  [saved] {path}")       #แสดงว่า save ไฟล์ภาพไว้ที่ไหนสักหน่อย Ex. [saved] output/name.png


# ------------------------------------------------------------------
# 1) โหลดข้อมูล
# ------------------------------------------------------------------
print("=" * 60)
print("1) โหลดข้อมูล")
print("=" * 60)
df = pd.read_csv(CSV_PATH)         # pandas แปลง CSV เป็น DataFrame. df ก็มาจาก DataFrame นั่นแหละ 
# DataFrame คือตารางข้อมูลที่ Pandas จัดการให้เรา โดยมี Row, Column, Index

# คอลัมน์แรกเป็น index ที่ไม่มีชื่อ (Unnamed: 0) -> ตัดทิ้ง
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed") or c == ""])  #drop() คือการลบข้อมูลออกจาก DataFrame
#ตรงนี้กำหนดลบทั้ง column ที่ระบุ ซึ่งในนี้จะเป็นการใช้ for ไล่ดูไปทีละ column จาก df.column ว่า column ไหนขึ้นด้วย "Unnamed" 
# หรือ ไม่มีชื่อบ้าง ก็ลบ column นั้นทิ้งไปเลย ซึ่งในที่นี้ก็คือลบแถวแรกซึ่งเป็นข้อลำดับเพชร 1 2 3...เฉยๆนั่นเอง เพราะเลขข้อไม่ได้มีนัยยะสำคัญอะไรกับคำตอบที่กำลังหา
# แต่ว่าเราอาจไม่ได้รู้ว่า column นี้ที่จะลบชื่อไร เพราะงั้นเลยตั้ง if มาเนี่ยแหละ

print(f"ขนาดข้อมูล: {df.shape[0]:,} แถว x {df.shape[1]} คอลัมน์")
print(df.head())
print("\nชนิดข้อมูล:")
print(df.dtypes)

# ------------------------------------------------------------------
# 2) ทำความสะอาดข้อมูล (Data Cleaning)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("2) ทำความสะอาดข้อมูล")
print("=" * 60)
print("ค่าว่าง (missing) ต่อคอลัมน์:")
print(df.isna().sum().to_string()) 

n_dup = df.duplicated().sum()
print(f"\nแถวซ้ำ: {n_dup:,} แถว -> ลบออก")
df = df.drop_duplicates().reset_index(drop=True)

# เพชรที่ x, y หรือ z = 0 ไม่สมเหตุสมผลทางกายภาพ
bad_dim = (df[["x", "y", "z"]] == 0).any(axis=1)
print(f"แถวที่มีขนาด x/y/z เป็น 0: {bad_dim.sum()} แถว -> ลบออก")
df = df[~bad_dim]

# ค่าผิดปกติรุนแรง (เช่น y = 58.9, z = 31.8 ซึ่งน่าจะเป็นข้อมูลพิมพ์ผิด)
outlier_dim = (df["y"] > 20) | (df["z"] > 20)
print(f"แถวที่ y หรือ z > 20 mm (ผิดปกติ): {outlier_dim.sum()} แถว -> ลบออก")
df = df[~outlier_dim].reset_index(drop=True)

# กำหนดชนิด category แบบมีลำดับ
df["cut"] = pd.Categorical(df["cut"], categories=CUT_ORDER, ordered=True)
df["color"] = pd.Categorical(df["color"], categories=COLOR_ORDER, ordered=True)
df["clarity"] = pd.Categorical(df["clarity"], categories=CLARITY_ORDER, ordered=True)

print(f"\nหลังทำความสะอาดเหลือ {len(df):,} แถว")

# ------------------------------------------------------------------
# 3) สถิติเชิงพรรณนา (Descriptive Statistics)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("3) สถิติเชิงพรรณนา")
print("=" * 60)
print(df.describe().round(2).to_string())

for col in ["cut", "color", "clarity"]:
    print(f"\nจำนวนเพชรแยกตาม {col}:")
    print(df[col].value_counts().sort_index().to_string())

print("\nราคาเฉลี่ย / มัธยฐาน แยกตาม cut:")
print(df.groupby("cut", observed=True)["price"].agg(["mean", "median", "count"]).round(0).to_string())

# ------------------------------------------------------------------
# 4) การสร้างภาพข้อมูล (Data Visualization)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("4) สร้างกราฟ")
print("=" * 60)

# 4.1 การกระจายตัวของราคา (เทียบแบบปกติและ log scale)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(df["price"], bins=60, kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title("Price Distribution")
axes[0].set_xlabel("Price (USD)")
sns.histplot(np.log10(df["price"]), bins=60, kde=True, ax=axes[1], color="#55A868")
axes[1].set_title("Price Distribution (log10)")
axes[1].set_xlabel("log10(Price)")
save(fig, "01_price_distribution.png")  #fig คือ figure ที่เก็บกราฟทั้งสองอันของเราไว้อยู่ แล้วฟังก์ชันนี้จะสั่งปิดกราฟออกจาก Matplotlib เพราะเดี๋ยวมีทำกราฟอื่นๆอีก อาจสะสมการใช้ memory โดยไม่จำเป็นนั่นเองง

# 4.2 การกระจายตัวของ carat ใช้กราฟตัวเดียวพอ carat มันเลขน้อยมากๆอยู่ละ
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.histplot(df["carat"], bins=60, ax=ax, color="#C44E52")
ax.set_title("Carat Distribution")
ax.set_xlabel("Carat")
save(fig, "02_carat_distribution.png")

# 4.3 จำนวนเพชรตามหมวดหมู่ (cut / color / clarity)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col in zip(axes, ["cut", "color", "clarity"]):
    sns.countplot(data=df, x=col, ax=ax, hue=col, palette="viridis", legend=False, dodge=False)
    ax.set_title(f"Count by {col.capitalize()}")
save(fig, "03_category_counts.png")

# 4.4 ราคาเทียบกับ carat (เห็นความสัมพันธ์ไม่เป็นเส้นตรง)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(df["carat"], df["price"], s=3, alpha=0.2, color="#4C72B0")  # s(size ของจุด) alpha(ความทึบของจุด 0-1)
ax.set_title("Price vs Carat")
ax.set_xlabel("Carat")
ax.set_ylabel("Price (USD)")
save(fig, "04_price_vs_carat.png")

# 4.5 ราคาเทียบกับ carat แยกสีตาม clarity
fig, ax = plt.subplots(figsize=(9, 6))
sns.scatterplot(
    data=df.sample(min(15000, len(df)), random_state=42),  #จำรูปแบบการสุ่ม sample ไว้ ครั้งหน้าผลสุ่มเหมือนเดิมเสมอ
    x="carat", y="price", hue="clarity", palette="viridis", s=8, alpha=0.6, ax=ax,
)
ax.set_title("Price vs Carat by Clarity")
save(fig, "05_price_vs_carat_by_clarity.png")

# 4.6 Boxplot ราคาตาม cut / color / clarity
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col in zip(axes, ["cut", "color", "clarity"]):
    sns.boxplot(data=df, x=col, y="price", ax=ax, hue=col, palette="Set2",
                legend=False, fliersize=1, dodge=False)
    ax.set_title(f"Price by {col.capitalize()}")
save(fig, "06_price_boxplots.png")

# 4.7 ราคาเฉลี่ยของแต่ละ cut x clarity (heatmap) pandas คำนวณค่า mean ของ price ในแต่ละคู่ cut x clarity
pivot = df.pivot_table(index="cut", columns="clarity", values="price",
                       aggfunc="mean", observed=True)     
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
ax.set_title("Average Price: Cut x Clarity")
save(fig, "07_heatmap_cut_clarity.png")

# 4.8 Correlation heatmap ของตัวแปรเชิงตัวเลข
num_cols = ["carat", "depth", "table", "price", "x", "y", "z"]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Matrix")
save(fig, "08_correlation_heatmap.png")

print("\nความสัมพันธ์กับ price (เรียงจากมากไปน้อย):")
print(corr["price"].drop("price").sort_values(ascending=False).round(3).to_string())

# 4.9 ราคาต่อ carat (price per carat) ตามคุณภาพ
df["price_per_carat"] = df["price"] / df["carat"]  # column ใหม่ price_per_carat
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col in zip(axes, ["cut", "color", "clarity"]):
    sns.barplot(data=df, x=col, y="price_per_carat", ax=ax, hue=col,
                palette="mako", legend=False, errorbar=None, dodge=False)  #errorbar(เส้นแสดงความเชื่อมั่น)
    ax.set_title(f"Avg Price per Carat by {col.capitalize()}")
save(fig, "09_price_per_carat.png")

# 4.10 pairplot ของตัวแปรสำคัญ (สุ่มตัวอย่างเพื่อความเร็ว)
pp = sns.pairplot(
    df.sample(3000, random_state=42),
    vars=["carat", "depth", "table", "price"],
    hue="cut", palette="viridis", plot_kws={"s": 8, "alpha": 0.5},
)
pp.figure.suptitle("Pairplot of Key Variables", y=1.02)    # กำหนดชื่อทั้งกราฟ
pp.savefig(OUT_DIR / "10_pairplot.png", dpi=110)
plt.close("all")
print(f"  [saved] {OUT_DIR / '10_pairplot.png'}")

# ------------------------------------------------------------------
# 5) โมเดลทำนายราคาแบบเบื้องต้น (scikit-learn)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("5) โมเดลทำนายราคา (Linear Regression บน log scale)")
print("=" * 60)
try:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split

    model_df = df.copy()
    # แปลงหมวดหมู่เป็นเลขตามลำดับคุณภาพ
    for col in ["cut", "color", "clarity"]:
        model_df[col] = model_df[col].cat.codes
    model_df["log_carat"] = np.log(model_df["carat"])

    X = model_df[["log_carat", "cut", "color", "clarity", "depth", "table"]]
    y = np.log(model_df["price"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lr = LinearRegression().fit(X_train, y_train)
    pred = lr.predict(X_test)

    print(f"R^2 (log price)       : {r2_score(y_test, pred):.4f}")
    print(f"MAE (USD, แปลงกลับ)   : {mean_absolute_error(np.exp(y_test), np.exp(pred)):,.0f}")
    print("\nสัมประสิทธิ์ของแต่ละปัจจัย:")
    for name, coef in zip(X.columns, lr.coef_):
        print(f"  {name:<10}: {coef:+.4f}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(np.exp(y_test), np.exp(pred), s=3, alpha=0.25, color="#4C72B0")
    lim = [0, max(np.exp(y_test).max(), np.exp(pred).max())]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted Price")
    save(fig, "11_actual_vs_predicted.png")
except ImportError:
    print("ไม่พบ scikit-learn -> ข้ามส่วนโมเดล (pip install scikit-learn)")

# ------------------------------------------------------------------
# 6) สรุปข้อค้นพบ (Key Insights)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("6) สรุปข้อค้นพบ")
print("=" * 60)
r_carat = corr.loc["carat", "price"]
best_cut = df.groupby("cut", observed=True)["price"].mean().idxmax()
best_clarity = df.groupby("clarity", observed=True)["price"].mean().idxmax()
print(f"- carat มีความสัมพันธ์กับราคาสูงสุด (r = {r_carat:.2f}) และความสัมพันธ์ไม่เป็นเส้นตรง")
print(f"- cut ที่ราคาเฉลี่ยสูงสุดคือ '{best_cut}' (ซึ่งไม่ใช่ Ideal เพราะเพชรชั้นเกรดต่ำมักมีขนาดใหญ่กว่า)")
print(f"- clarity ที่ราคาเฉลี่ยสูงสุดคือ '{best_clarity}'")
ppc_clarity = df.groupby("clarity", observed=True)["price_per_carat"].mean()
print(f"- ราคาต่อ carat ต่ำสุดอยู่ที่ clarity '{ppc_clarity.idxmin()}' ({ppc_clarity.min():,.0f} USD/carat) ขณะที่ cut และ color ต่างกันไม่มากนัก")
print("- ราคาเฉลี่ยรวมของแต่ละ cut/color/clarity ถูกบิดเบือนด้วยขนาด (carat) จึงควรเทียบแบบควบคุม carat เช่น ใน price per carat หรือโมเดลถดถอย")
print(f"\nเสร็จสิ้น — กราฟทั้งหมดอยู่ในโฟลเดอร์ '{OUT_DIR}/'")
