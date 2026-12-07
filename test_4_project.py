from pathlib import Path
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt # pyplot เป็น module ย่อยของ matplotlib อีกที รวมคำสั่ง basic สำหรับการวาดกราฟ
import seaborn as sns
import numpy as np

# print(Path.cwd())           #ดูว่าไฟล์ตอนนี้มันอ่าน/ทำงาน/ดู directory ไหนอยู่ -> /Users/sinnonthakarn/Python/Python_Project/Diamond_Analysis_Project

PROJECT_DIR = Path(__file__).resolve().parent #คือหาตำแหน่งไฟล์นี้(diamond_analysis.py)โดยไม่ accord to working directory อะไร --> ก็จะได้เส้นทางของไฟล์นี้มาเก็บเลยตรงๆ ง่ายดี

CSV_PATH = PROJECT_DIR / "diamonds.csv"  # ต่อไฟล์ diamons.csv เข้ามากับไอ้ไฟล์นี้(diamond_analysis.py)เก็บในตัวแปรนี้แหละ


# print(PROJECT_DIR)
# print(CSV_PATH)

# ------------------------------------------------------------------
# 1) โหลดข้อมูล
# ------------------------------------------------------------------

df = pd.read_csv(CSV_PATH)    #อ่านไฟล์ diamonds.csv ไว้ในตัวแปร df หรือก็คือการโหลด CSV นี้เป็น DataFrame

# print(df)                     #ปริ้น DataFrame มาดูหน่อยซิ
# print(df.head())              #ลองปริ้น 5 บรรทัดแรกมาดู

df_shape = df.shape
print(f"มีทั้งหมด {df_shape[0]} แถว และ {df.shape[1]} คอลัมม์")
# print(df.shape)               #ดูจำนวน row และ column มาเป็น Tuple
# print(df.columns)
# print(df.dtypes)              #ดูจำนวน ว่าแต่ละ column เก็บตัวแปรประเภทอะไรไว้บ้าง โดย object มักจะเป็น str 

df = df.drop(columns=["Unnamed: 0"])  #ลองลบ colums "Unnamed: 0" ทิ้ง
# เฉกเช่น string method เราต้องเก็บตัวแปรมาด้วย เพราะ method นี้ไม่ได้มีผลเข้าตัวแปรเดิมแบบ List method
# print(df)

# ------------------------------------------------------------------
# 2) ทำความสะอาดข้อมูล (Data Cleaning)
# ------------------------------------------------------------------

# print(df.isna().sum().to_string())     #เช็คว่ามีช่องไหนใน columns นั้นๆว่ามีค่าว่างๆไหมเป็น true แล้วรวมช่องที่ว่างๆพวกนั้นของในแต่ละ columns
# โดยที่ยังไง true(ค่าว่าง) = 1 และ false(มีข้อมูล) = 0 อยู่แล้ว เพราะงั้นใช้ sum() ได้เลย แล้วแปลงเป็น string สักหน่อยเพื่อแสดงมาเป็นข้อความแบบจัดรูปแบบ
# และ gladly ในไฟล์ diamonds.csv ของเรานั้นไม่มีช่องว่างๆเลยแม้แต่ columns เดียว!

n_dup = df.duplicated().sum()      #ตรวจสอบว่าแต่ละแถวมีข้อมุลซ้ำไหม ไม่ซ้ำก็ false ซ้ำก็ true ใน DataFrame ที่ชื่อ n_dup นี้ แล้วเช่นเคย รวมแถวที่ซ้ำกัน
print(f"\nแถวซ้ำ: {n_dup:,} แถว -> ลบออก")
df = df.drop_duplicates().reset_index(drop=True)  #ลบข้อมูลซ้ำนั้นออก แล้วจัดเรียง index ใหม่ให้ด้วย ถ้าไม่มี drop=True pandas จะเอาเลข index เดิมไปสร้าง column ใหม่ชื่อว่า "index" ซึ่งจะเกะกะ
# print(df)

# เอาแถว(เพชร)ที่ดั๊นน มี scale x, y, z เท่ากับ 0 เฉย ใครไปเก็บข้อมูลมาว่ะ เลยต้องไม่เอาอะดิ
bad_dim = (df[["x", "y", "z"]] == 0).any(axis=1)  
#โดยที่ pandas จะทำ condition แบบนี้ได้เลยแล้วมันจะตรวจไปทุกๆแถว แทนที่จะต้องมานั่ง for loops if-else อยู่
#axis=1 จะเป็นแนวนอน, axis=0 จะเป็นแนวตั้ง
#ซึ่งจะตรวจว่าใน x, y, z ของแถวๆนั้น(เพชรเม็ดนั้น)ว่ามีเป็น 0 ไหม ถ้าใช่ก็จะ เป็น true ไปใน series bad_dim
# print(bad_dim)
df = df[~bad_dim] # ให้ df เอาแถวที่ใน bad_dim เป็น false ซึ่งไปโดน ~ เลยกลายเป็น true นั่นเอง
# print(df)
#เป็นการเก็บไว้เฉพาะแถวที่ไม่มี x, y, z = 0

#----เสริม----
# Dataframe ต่างกับ Series ตรงที่ df เป็นตาราง 2 มิติ มี series เป็นแค่ 1 มิติ มี column เดียวเลย
# df["x"]   ---> Series เพราะเลือกมาเพียงแค่ column เดียว
# df[["x"]] ---> Dataframe เพราะเลือกมาเป็นตารางที่มี 1 column

#คัดค่าผิดรุนแรง
outlier_dim = (df["y"] > 20) | (df["z"] > 20)
#คือการให้ pandas นำค่า y ใน series df["y"] แต่ละแถวไปเช็คตามเงื่อนไขว่า มากกว่า 20 ไหม ---> เป็น boolean series เช่นเคยเก็บในตัวแปร ถ้าเป็นค่าผิดรุนแรงสัก column(y, z) ก็ True
# ส่วน | ทำหน้าที่เป็น or ใน pandas
# ส่วนเพชรขนาด y, z ต้องน้อยกว่า 20 mm เหรอ ซึ่่งเป็นเพียงการกำหนดขอบเขตเท่านั้น
print(f"แถวที่ y หรือ z > 20 mm (ผิดปกติ): {outlier_dim.sum()} แถว -> ลบออก") # เหมือนเดิม ลองเช็คดูว่ามีกี่แถวที่ไม่น่าจะใช่
df = df[~outlier_dim].reset_index(drop=True) #เหมือนเดิม เอาเฉพาะแถว(เม็ด)ที่ไม่ใช่ค่าผิดรุนแรง จัด index ใหม่ให้ด้วย
# print(df)

#----เสริม----
# print(df[["x", "y", "z"]].describe())
# .descibe() เป็นการสรุปข้อมูลเชิงสถิติ mean, std(ส่วนเบี่ยงเบน), min, quartile, median, max เราลองดูของ columns ยาว กว้าง สูง
# (25%, 50%, 75% คือ quartile 1, median, 3 )
# เสริมนิดนึง std ส่วนเบี่ยงเบนมาตรฐานคือ บอกว่าข้อมูลสกระจายห่างจาก mean มากน้อยแค่ไหน ต่ำ -> ข้อมูลส่วนใหญ่ใกล้ mean สูง -> กระจายตัวมาก 555555

# Categorical Data
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

df["cut"] = pd.Categorical(df["cut"], categories=CUT_ORDER, ordered=True)
df["color"] = pd.Categorical(df["color"], categories=COLOR_ORDER, ordered=True)
df["clarity"] = pd.Categorical(df["clarity"], categories=CLARITY_ORDER, ordered=True)
# นำ series ของแต่ละ column นี้มาแปลงเป็นข้อมูลชนิด Categorical แล้วกำหนดว่ามี categories อะไรบ้าง เรียงยังไง ตามlist นั้นๆ พร้อมกับกำชับว่าหมวดหมู่เหล่านี้มีลำดับ
# โดยมันจะเรียงจากต่ำไปสูง list เลยต้องเขียนแบบนั้น
# list ที่ใช้เป็น categories คือตัวกำหนดลำดับ ส่วน ordered=True คือการบอก pandas ว่าให้ลำดับเหล่านั้นมีความหมาย
# print(df["cut"])  #ลองดู series cut และ ลำดับ
# print(df["color"])
# print(df["clarity"])
# print(df["cut"].sort_values())  # series แบบเรียงให้แล้ว ลำดับน้อยสุดมาก่อน

print(f"\nหลังทำความสะอาดเหลือ {len(df):,} แถว")

# ------------------------------------------------------------------
# 3) สถิติเชิงพรรณนา (Descriptive Statistics)
# ------------------------------------------------------------------

# print(df.describe().round(2).to_string())
# สรุปข้อมูลเชิงสถิติของ Dataframe ปัด demical 2 ตำแหน่ง
# การใช้ .to_string() เผื่อบางทีตารางใหญ่เกินจนตอน print() แล้วโดนตัดทอน (...) --> pandas แปลงตารางทั้งหมดเป็น string เพื่อให้แสดงผลให้ครบ
# แล้วก็ยังสามารถนำไปรวมกับข้อความอื่นหรือเขียนลง .txt ได้ แม้ว่าใน Project นี้จะไม่ได้สร้างความแตกต่างอะไรเท่าไหร่
# และทั้งสอง method นี้ไม่ใช่ in-place

# for col in ["cut", "color", "clarity"]:
#     print(f"\nจำนวนเพชรแยกตาม {col}:")
#     print(df[col].value_counts().sort_index().to_string())
    # value_counts() #นับจำนวนแต่ละ categories ใน column
    # sort_index() #เรียง output ของ value_counts() ตาม ordered ที่เราจัดไว้ของแต่ละ column (ต่ำไปสูง)

# print("\nราคาเฉลี่ย / มัธยฐาน แยกตาม cut:")
# print(df.groupby("cut", observed=True)["price"].agg(["mean", "median", "count"]).round(0).to_string())
# ลองจัดกลุ่มข้อมูลเพื่อเปรียบเทียบของ column cut ด้วย groupby() โดยจะเป็นการให้ pandas จัดกลุ่มที่มีค่า categories ของ column (ต่อ)
# cut เหมือนกันให้อยู่ในกลุ่มเดียวกัน ideal ก็อยู่กับ ideal อันไหน categories ไหนก็อยู่ด้วยกัน
# observed=True คือแสดงเฉพาะ categories ที่มีข้อมูลจริงใน df ข้าม categories ที่ว่างเปล่าเช่นทะลึ่งไปเพิ่มชื่อแปลกๆใน CUT_ORDER
# แต่ใน df ไม่มี categories นี้ก็ไม่ต้องเก็บมาแสดงผลหรือคิดต่ออะไร แล้วก็เลือกดูแค่ column price เพื่อเอามาวิเคราะห์ราคา
# agg() มาจาก aggregate ใช้คำนวณที่ต้องการกับแต่ละกลุ่มจาก groupby() หลายสถิติพร้อมกันได้ ก่อนจะปัดเป็น decimal 0 ตำแหน่ง แล้ว to_string()
# *****หรือง่ายๆก็คือ เอา column price มาจัดแบ่งกลุ่มตาม categories ใน column cut แล้วหา mean median count*****


# ------------------------------------------------------------------
# 4) การสร้างภาพข้อมูล (Data Visualization) ถึงเวลาของ matplotlib และ seaborn
# ------------------------------------------------------------------

# 4.1 ดูการกระจายตัวของราคาเพชร (ปกติและ log scale)
# fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
# plt.subplots() ใช้สร้างหน้ากระดาษกราฟ(figure) และพท.วาดกราฟ(axes) มีแกน x, y เพื่อสร้างกราฟเดียวหรือจัดกราฟย่อยหลายๆกราฟเป็นตารางแถวและคอลัมม์ในรูปเดียว
# จัดสเกลให้เป็น 1 แถว 2 คอลัมม์(2 กราฟ) ปรับค่า fig กว้าง 12 นิ้ว สูง 4.5 นิ้ว ตอนนี้ axes[0] คือกราฟตัวซ้าย axes [1] คือตัวขวา
# ปล.ถ้าไม่ได้กำหนด figsize matplotlib ส่วนใหญ่จะเซ็ทเอาเอง

# ------- ตัวอย่างการใช้ matplotlib ทำกราฟ---------
# fig, axes = plt.subplots(1, 2, figsize=(8, 4))

# axes[0].plot([1, 2, 3], [2, 4, 6])        # plot กราฟเส้น แกน x ตามด้วย y
# axes[0].set_title("Graph one")
# axes[1].bar(["A", "B", "C"], [5, 8, 3])   # plot กราฟแท่ง แกน x ตามด้วย y
# axes[1].set_title("Graph two")

# plt.tight_layout()
# print(axes) # axes เป็น array
# plt.show()
# ----------------------------------------------

# sns.histplot(           #เราจะใช้ seaborn สร้าง histogram แทนเพราะน่าจะสวยกว่า
#     df["price"],        #เอา column price มาวาด
#     stat="percent",
#     bins=60,            #แบ่งช่วงข้อมูลออกเป็น 60 ช่วง เราไม่สามรถสร้างแท่งกราฟแยกสำหรับ literally ทุกราคาได้ จึงต้องแบ่งออกเป็นช่วงกลุ่มสั้นๆ ยิ่ง bins มากยิ่งละเอียดมาก(มีหลายช่วงมากขึ้น) หนึ่งแท่งกราฟจะผอม ถ้าช่วงน้อย หนึ่งแท่งกราฟก็อ้วน
#     kde=True,           #(Kernel Density Estimation)ให้มีเส้นโค้งแสดงความหนาแน่นของข้อมูล ถ้า False ก็ไม่มี ไม่ต้องเขียนเหอะแบบนั้น
#     ax=axes[0],         #apply กับพท.วาดกราฟที่ 1
#     color="#4C72B0"  
# )
#แล้วการปรับแกน ชื่อ การ save หรือการแสดงออกมาจะให้ matplotlib จัดการต่อให้ เอาง่ายๆ seaborn มาวาดกราฟให้เฉยๆ
# plt.show()
# sns.histplot(
#     np.log10(df["price"]),  #ใช้ numpy ลองใส่ log ฐาน 10 ไปในแต่ละค่า price ใน series column price เพื่อดูการกระจายข้อมูลที่มีช่วงค่ากว้างได้ชัดขึ้น ถ้าข้อมูลมีตั้งแต่ 100-10000 ทำงี้ก็จะมีเป็นช่วง 2-4 เองง
#     bins=60,
#     kde=True,
#     ax=axes[1],
#     color="#FE0000"
# )
# plt.show() # ซึ่งจะ show ทุกกราฟที่ matplotlib เปิดอยู่เลยนั่นเอง
# *** seaborn จะ default ให้แกน y เป็น count(จำนวนที่ price เท่านั้นๆๆ)เลย แต่ถ้าอยากกำหนดอย่างอื่นเช่นเป็น percent ก็ใส่ stat="percent" ได้

# ----tutorial ตกแต่งกราฟอีกนิด ด้วย matplotlib----
# axes[0].set_title("Price Distribution")  # ตั้งชื่อกราฟ
# axes[0].set_xlabel("Price (USD)")        # ตั้งชื่อแกน x
# axes[0].set_ylabel("Percent")            # ตั้งชื่อแกน y ซึ่งในนี้ไม่จำเป็น

# axes[1].set_title("การกระจายตัวของราคาเพชร (log10)")  
# axes[1].set_xlabel("log10(Price)")        
# axes[1].set_ylabel("จำนวนเพชรต่อราคา")             
# จะสังเกตุได้ว่ามันไม่รองรับ ภาษาไทย
# plt.show()
# แต่ว่า project เราไม่ได้ต้องการแค่แสดงออกมาตอนรันแค่นี้ เราต้องการไฟล์ภาพเข้ามาดูเลย นั่นเลยทำให้ pathlib มีบท

# 4.3 จำนวนเพชรตามหมวดหมู่ (cut / color / clarity)
# fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))    #กราฟ 3 อันใน figure เดียวไปเลย เรียงแนวนอน 1 แถว 3 column นั่นเอง
# for ax, col in zip(axes, ["cut", "color", "clarity"]):
    # sns.countplot(data=df, x=col, ax=ax, hue=col, palette="viridis", legend=False, dodge=False)
    # countplot ใช้สร้างกราฟจำนวนสำหรับ categorical data นั่นเอง ก่อนหน้านี้เป็นตัวเลขเลยใช้ histplot
    # zip คือการนำสมาชิกตำแหน่งเดียวกันตอน for นั้นๆของแต่ละ list มาจับคู่กัน(จนกว่า list ที่สั้นกว่าจะหมด) ---> จะได้เป็น axes[0] คู่ cut, axes[1] คู่ color, axes[2] คู่ clarity จะได้ไม่ต้องเขียนสร้างกราฟซ้ำ 3 รอบอยู่แบบอันแรก
    # hue จะกำหนดว่าแบ่งข้อมูลตามอะไร เพื่อให้แต่ละกลุ่มมีสีแตกต่างกัน ซึ่งในนี้ก็ตาม column
    # palette ใช้กำหนดชุดสีที่ seaborn นำไปใช้กับกราฟ "viridis" เป็นชุดสีสำเร็จรูปที่ไล่จากโทนสีเข้มไปสว่างเลย
    # seaborn อาจสร้าง legend ซึ่งคือตางรางอธิบายสี ซึ่งเราไม่เอา เดี๋ยวสร้างชื่อ แกน x เอา
    # โดยทั่วไป ถ้าใช้ hue เพื่อแบ่งกลุ่มย่ยอย แท่งกราฟอาจถูกวางแยกข้างกัน แต่พอกำหนด dodge = False จะไม่แยกแท่งออกเป็นตำแหน่งข้างกัน category เดียวกันก็ซ้อนไปซะ
    # ax.set_title(f"Count by {col.capitalize()}")  # ตั้งชื่อ

# plt.show()


# # 4.8 Correlation heatmap ของตัวแปรเชิงตัวเลข
num_cols = ["carat", "depth", "table", "price", "x", "y", "z"]
corr = df[num_cols].corr()          
# print(corr)
# # คำนวณ correlation ระหว่าง column ที่เลือกมา ---> ได้ dataframe แบบตารางเรียกว่า correlation matrix ที่สรุปค่าความสัมพันธ์เชิงเส้นของแต่ละ column ยิ่งมากใกล้ 1 คสพ.ยิ่งสูง
# fig, ax = plt.subplots(figsize=(7.5, 6))
# sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
# heatmap คือสร้างกราฟตารางสีจากข้อมูลที่เป็น matrix, corr คือ corelation ที่คำนวณไว้, annot คือแสดงตัวเลขไว้ในแต่ละช่อง, fmt ในนี้คือแสดงเลขทศนิยม 2 ตำแหน่ง
# cmap คือชุดสี, center = 0 คือกำหนดให้ค่า 0 เป็นจุดกึ่งกลางของชุดสี, ax ก็ระบุว่าวาดลงตรงนี้แหละ มี ax เดียวอยุ่ละ
# ax.set_title("Correlation Matrix")
# plt.show()

# print("\nความสัมพันธ์กับ price (เรียงจากมากไปน้อย):")
# print(corr["price"])
# print(corr["price"].drop("price").sort_values(ascending=False).round(3).to_string())
# corr["price"] ก็เลือกค่า correlation ของทุกตัวแปรทุกตัวเทียบกับ price หรือคือเอา series corr column "price" มาprint/คิด
# แต่ก็ไม่ต้องเอาคสพ. price กับ price น่ะนะ แล้วก็เรียงค่าจากมากไปน้อย ปัดทศนิยม 3 ตำแหน่ง แล้ว to_string() ตามเดิม
# แล้วก็ได้มากันว่าตัวแปรที่สัมพันธ์กันกับราคามากที่สุดแล้วคือ carat แถมใกล้ 1 มากด้วย ไปในทางแปรผันตรง

df["price_per_carat"] = df["price"] / df["carat"]
# print(df)

# 4.10 pairplot ของตัวแปรสำคัญ (สุ่มตัวอย่างเพื่อความเร็ว)
# pp = sns.pairplot(
#     df.sample(3000, random_state=42),
#     vars=["carat", "depth", "table", "price"],
#     hue="cut", palette="viridis", plot_kws={"s": 8, "alpha": 0.5},
# )
# print(pp)
# import sys

# print(sys.executable) # ตรวจสอบ interpreter ที่กำลีังทำงานจริงๆ
# print(sys.version)

# ------------------------------------------------------------------
# 5) โมเดลทำนายราคาแบบเบื้องต้น (ไม่บังคับ — ต้องมี scikit-learn)
# ------------------------------------------------------------------
print("5) โมเดลทำนายราคา (Linear Regression บน log scale)")
try:
    from sklearn.linear_model import LinearRegression           # model เรียนรู้คสพ.และทำนายค่า
    from sklearn.metrics import mean_absolute_error, r2_score   # วัดความคลาดเคลื่อนของการทำนาย กับ ใช้วัดว่า model อธิบายความแปรปรวนของข้อมูลได้ดีแค่ไหน
    from sklearn.model_selection import train_test_split        # ใช้แบ่งข้อมูลออกเป็น train และ test
   
    model_df = df.copy()                                        # copy dataframe มาใส่ตัวแปรใหม่เพราะจะมีการปรับแปลงข้อมูลแล้วไม่อยากให้กระทบ dataframe เดิม ต้อง copy() ถ้า = เลยมันจะยังส่งผล
        # แปลงหมวดหมู่เป็นเลขตามลำดับคุณภาพเพราะ machine learning model are mostly require data in number
    for col in ["cut", "color", "clarity"]:
        model_df[col] = model_df[col].cat.codes                 # กำหนดรหัสตัวเลขตามลำดับใน list ที่ตั้งไว้ (Fair = 0, Good = 1, Very Good = 2, ...)
    model_df["log_carat"] = np.log(model_df["carat"])           # column ใหม่เป็นค่าใน carat ไปใส่ ln(x) ได้ 1 -> 0, 2 -> 0.693, ... เพื่อให้อาจ train คสพ.กับข้อมูลที่มีค่ากว้างได้เหมาะ

    X = model_df[["log_carat", "cut", "color", "clarity", "depth", "table"]]    # x คือ feature(คุณสมบัติที่เราใช้ป้อนให้ model) เป็น dataframe เพราะเราใช้ [[]]
    y = np.log(model_df["price"])                                               # y คือ target(สิ่งที่เราต้องการให้ทำนาย) แล้วก็แปลง log ด้วยเช่นกัน
    # แบ่งข้อมูลเป็นหมื่นๆแถวมาเป็นใช้สำหรับ train แล้วก็มีส่วนที่ test ด้วย เป็น 80 : 20
    # train ก็เหมือนการให้ดูข้อสอบพร้อมเฉลยแล้วให้มันหาเอาว่าทำไมข้อนั้นๆตอบแบบนั้น ส่วน test ก็คือให้โจทย์มาทำ ไม่มีเฉลย
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    lr = LinearRegression().fit(X_train, y_train)               # สร้าง model LinearRegression แล้วให้เรียนรู้คสพ.ระหว่างคุณสมบัติต่างๆของเพชรกับราคาไว้ในแล้วเก็บ model ที่ฝึกเสร็จใน lr
    pred = lr.predict(X_test)                                   # นำคุณสมบัติเพชร(ในชุดทดสอบ)ไปทำนายเก็บใน pred

    print(f"R^2 (log price)       : {r2_score(y_test, pred):.4f}")                              
    # r2 คือค่าที่บอกว่า model อธิบายความแปรปรวนของราคาได้ดีแค่ไหน 1 -> เป๊ะมาก perfect, 0.8 -> 80%, 0.5 -> 50%, 0 -> ไม่ดีกว่าทำนายด้วยค่าเฉลี่ยของชุดทดสอบ, ติดลบ -> แย่กว่าการทำนายด้วยค่าเฉลี่ย
    # ซึ่งอันนี้ก็คือเอา y_test กับ pred มาเทียบกันนั่นเอง
    print(f"MAE (USD, แปลงกลับ)   : {mean_absolute_error(np.exp(y_test), np.exp(pred)):,.0f}")   
    # MAE คือค่าที่บอกว่าโดยเฉลี่ยแล้ว model ทำนายคลาดเคลื่อนจากราคาจริงเท่าไหร่ ซึ่งก็แค่ใช้เรื่องค่าเฉลี่ยของค่าความคลาดเคลื่อนเลย
    # ก็เทียบกันดังเดิม แต่ต้องแปลงกลับเป็นตัวเลขจริงๆเดิมด้วยเพราะตอนนี้อย่าลืมว่าเป็น log อยู่ pred ที่ถูกคำนวณก็เช่นกัน เลยใช้ np.exp() ซึ่งก็คือ function กลับของ np.log()
    print("\nสัมประสิทธิ์ของแต่ละปัจจัย:")
    for name, coef in zip(X.columns, lr.coef_):   # lr.coef_ คือค่าสัมประสิทธิ์ที่ model เรียนรู้ได้(ความชันของแต่ละ feature นั้นๆ)
        print(f"  {name:<10}: {coef:+.4f}")       # แสดงเครื่องหมาย +, - ทศนิยม4 ตำแหน่ง

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(np.exp(y_test), np.exp(pred), s=3, alpha=0.25, color="#4C72B0")   # matplotlib ทำกราฟ numpy แปลงกลับจาก log เป็น USD แกน x เป็นราคาจริงที่ใช้ test แกน y เป็นราคาที่ทำนาย
    lim = [0, max(np.exp(y_test).max(), np.exp(pred).max())]                # กำหนดขอบเขตของกราฟโดยเลือกค่าสูงสุดระหว่างราคาจริงกับราคาที่ทำนาย
    ax.plot(lim, lim, "r--", lw=1)                                          # สร้างประสีแดงเป็นเส้นอ้างอิงกรณีทำนายตรงกับราคาจริงพอดี ซึ่งก็ต้องมีความชันเป็น 1 นั่นเอง(เพราะแกน x เท่ากับแกน y แบบ 1 ต่อ 1 ในกรณีที่ถูก) lw คือความหนาของเส้น
    # เหนือประแดง คือทำนายสูงกว่าราคาจริง อีกแบบก็ตรงข้าม ถ้าห่างมากแสดงว่าคลาดเคลื่อนมาก
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted Price")
    # save(fig, "11_actual_vs_predicted.png")
    # plt.show()
    plt.close('all')
except ImportError:
    print("ไม่พบ scikit-learn -> ข้ามส่วนโมเดล (pip install scikit-learn)")

# ------------------------------------------------------------------
# 6) สรุปข้อค้นพบ (Key Insights)
# ------------------------------------------------------------------
r_carat = corr.loc["carat", "price"]             
# ดึงค่า correlation ระหว่าง carat กับ price ที่ทำไว้ตั้งแต่ตอนทำกราฟ
best_cut = df.groupby("cut", observed=True)["price"].mean().idxmax()
# คำนวณค่าราคาเฉลี่ยแยกตาม cut แล้ว idxmax() ก็คืนชื่อกลุ่มที่มีค่าเฉลี่ยสูงที่สุด
best_clarity = df.groupby("clarity", observed=True)["price"].mean().idxmax()
# same
print(f"- carat มีความสัมพันธ์กับราคาสูงสุด (r = {r_carat:.2f}) และความสัมพันธ์ไม่เป็นเส้นตรง")
print(f"- cut ที่ราคาเฉลี่ยสูงสุดคือ '{best_cut}' (ซึ่งไม่ใช่ Ideal เพราะเพชรชั้นเกรดต่ำมักมีขนาดใหญ่กว่า)")
print(f"- clarity ที่ราคาเฉลี่ยสูงสุดคือ '{best_clarity}'")
ppc_clarity = df.groupby("clarity", observed=True)["price_per_carat"].mean()
print(f"- ราคาต่อ carat ต่ำสุดอยู่ที่ clarity '{ppc_clarity.idxmin()}' ({ppc_clarity.min():,.0f} USD/carat) ขณะที่ cut และ color ต่างกันไม่มากนัก")
print("- ราคาเฉลี่ยรวมของแต่ละ cut/color/clarity ถูกบิดเบือนด้วยขนาด (carat) จึงควรเทียบแบบควบคุม carat เช่น ใน price per carat หรือโมเดลถดถอย")