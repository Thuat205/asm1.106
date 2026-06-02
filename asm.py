#   STARTUP LEARNX — PHÂN TÍCH DỮ LIỆU HÀNH VI NGƯỜI DÙNG
#   GIAI ĐOẠN 1: Khám phá dữ liệu (EDA)
#   FPT Polytechnic — Phân tích và Trực quan hóa Dữ liệu

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import random
import warnings
warnings.filterwarnings("ignore")

# Cấu hình font và style
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#f9f9f9"
plt.rcParams["font.size"] = 11
sns.set_theme(style="whitegrid", palette="muted")

# BƯỚC 1: TẠO DỮ LIỆU GIẢ LẬP (DATASET)
print("=" * 60)
print("  LEARNX — PHÂN TÍCH HÀNH VI NGƯỜI DÙNG (GIAI ĐOẠN 1)")
print("=" * 60)

random.seed(42)
np.random.seed(42)

n = 500
records = []

for i in range(n):
    age = random.randint(18, 30)
    reg_months_ago = random.randint(1, 18)

    r = random.random()
    if r < 0.25:
        utype = "ghost"
        study_hours = round(random.uniform(0, 2), 1)
        weekly_visits = random.randint(0, 1)
        completion = round(random.uniform(0, 5), 1)
        purchased = 0
        active = 0
    elif r < 0.60:
        utype = "active_free"
        study_hours = round(random.uniform(5, 20), 1)
        weekly_visits = random.randint(3, 7)
        completion = round(random.uniform(30, 70), 1)
        purchased = 0
        active = 1
    elif r < 0.85:
        utype = "converter"
        study_hours = round(random.uniform(15, 40), 1)
        weekly_visits = random.randint(5, 14)
        completion = round(random.uniform(60, 100), 1)
        purchased = 1
        active = 1
    else:
        utype = "churned"
        study_hours = round(random.uniform(1, 8), 1)
        weekly_visits = random.randint(1, 3)
        completion = round(random.uniform(5, 25), 1)
        purchased = 0
        active = 0

    # Outlier: super learner (2%)
    if random.random() < 0.02:
        study_hours = round(random.uniform(60, 90), 1)
        weekly_visits = random.randint(14, 21)
        utype = "super_learner"
        purchased = 1

    quiz_score = round(np.random.normal(65, 15), 1)
    quiz_score = max(0, min(100, quiz_score))
    courses_enrolled = random.randint(1, 8)

    records.append({
        "user_id": f"U{1000 + i}",
        "age": age,
        "reg_months_ago": reg_months_ago,
        "study_hours_total": study_hours,
        "weekly_visits": weekly_visits,
        "course_completion_pct": completion,
        "courses_enrolled": courses_enrolled,
        "avg_quiz_score": quiz_score,
        "purchased_premium": purchased,
        "is_active": active,
        "user_type": utype,
    })

df = pd.DataFrame(records)

# BƯỚC 2: GIỚI THIỆU & MÔ TẢ DỮ LIỆU
print("\n📋 BƯỚC 1: GIỚI THIỆU DỮ LIỆU")
print("-" * 40)
print(f"  Nguồn dữ liệu : LearnX – Nền tảng học trực tuyến AI")
print(f"  Số bản ghi    : {len(df)} người dùng")
print(f"  Số thuộc tính : {df.shape[1]} cột")
print(f"\n  Danh sách thuộc tính:")
for col in df.columns:
    print(f"    • {col} ({df[col].dtype})")

print("\n  Xem trước 5 dòng đầu:")
print(df.head().to_string(index=False))

# BƯỚC 3: LÀM SẠCH DỮ LIỆU
print("\n\n🧹 BƯỚC 2: KIỂM TRA & LÀM SẠCH DỮ LIỆU")
print("-" * 40)

# Kiểm tra missing values
missing = df.isnull().sum()
print(f"\n  Giá trị thiếu (missing values):")
if missing.sum() == 0:
    print("    ✅ Không có giá trị thiếu — dữ liệu sạch!")
else:
    print(missing[missing > 0])

# Kiểm tra trùng lặp
dup = df.duplicated().sum()
print(f"\n  Bản ghi trùng lặp: {'✅ Không có' if dup == 0 else f'⚠ {dup} bản ghi'}")

# Kiểm tra dữ liệu bất thường
print(f"\n  Kiểm tra ngoại lệ (outliers):")
outliers_df = df[df["study_hours_total"] > 50]
print(f"    ⚠ Người dùng học > 50 giờ: {len(outliers_df)} người (super learners)")
ghost_lazy = df[(df["user_type"] == "ghost") & (df["courses_enrolled"] > 3)]
print(f"    ⚠ Ghost đăng ký > 3 khóa nhưng không học: {len(ghost_lazy)} người")

# Thống kê mô tả
print(f"\n  Thống kê mô tả các cột số:")
desc = df[["study_hours_total", "weekly_visits", "course_completion_pct", "avg_quiz_score"]].describe().round(2)
print(desc.to_string())

# BƯỚC 4: PHÂN TÍCH & TRỰC QUAN HÓA
print("\n\n📊 BƯỚC 3: PHÂN TÍCH VÀ VẼ BIỂU ĐỒ")
print("-" * 40)

# Bảng màu cho các nhóm người dùng
COLOR_MAP = {
    "ghost":        "#888780",
    "active_free":  "#378ADD",
    "converter":    "#639922",
    "churned":      "#E24B4A",
    "super_learner":"#EF9F27",
}
LABEL_MAP = {
    "ghost":        "Ghost (Không học)",
    "active_free":  "Active Free (Học miễn phí)",
    "converter":    "Converter (Đã mua)",
    "churned":      "Churned (Rời bỏ)",
    "super_learner":"Super Learner",
}

user_counts = df["user_type"].value_counts()
colors_pie  = [COLOR_MAP[t] for t in user_counts.index]
labels_pie  = [f"{LABEL_MAP[t]}\n({v} người · {v/n*100:.1f}%)"
               for t, v in user_counts.items()]

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("LearnX — Phân tích Hành vi Người dùng (Giai đoạn 1)",
             fontsize=16, fontweight="bold", y=1.01)

# Biểu đồ 1: Pie chart phân phối nhóm
ax1 = axes[0, 0]
wedges, texts, autotexts = ax1.pie(
    user_counts.values, labels=None,
    autopct="%1.1f%%", colors=colors_pie,
    startangle=140, pctdistance=0.75,
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)
for at in autotexts:
    at.set_fontsize(9)
    at.set_color("white")
    at.set_fontweight("bold")
patches = [mpatches.Patch(color=COLOR_MAP[t], label=LABEL_MAP[t])
           for t in user_counts.index]
ax1.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.28),
fontsize=8, ncol=2, frameon=False)
ax1.set_title("Phân phối kiểu người dùng", fontweight="bold")

# Biểu đồ 2: Histogram số giờ học
ax2 = axes[0, 1]
ax2.hist(df["study_hours_total"], bins=20, color="#378ADD",
         edgecolor="white", linewidth=0.8)
ax2.axvline(df["study_hours_total"].mean(), color="#E24B4A",
            linestyle="--", linewidth=1.5,
            label=f"Trung bình: {df['study_hours_total'].mean():.1f}h")
ax2.axvline(50, color="#EF9F27", linestyle=":", linewidth=1.5,
            label="Ngưỡng outlier: 50h")
ax2.set_xlabel("Tổng giờ học")
ax2.set_ylabel("Số người dùng")
ax2.set_title("Phân phối số giờ học", fontweight="bold")
ax2.legend(fontsize=9)

# Biểu đồ 3: Completion % theo nhóm
ax3 = axes[0, 2]
group_order = ["ghost", "churned", "active_free", "converter", "super_learner"]
means_comp  = [df[df["user_type"] == g]["course_completion_pct"].mean() for g in group_order]
bars = ax3.bar([LABEL_MAP[g] for g in group_order], means_comp,
               color=[COLOR_MAP[g] for g in group_order],
               edgecolor="white", linewidth=0.8)
for bar, val in zip(bars, means_comp):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             f"{val:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax3.set_ylabel("Hoàn thành trung bình (%)")
ax3.set_ylim(0, 100)
ax3.set_title("Mức hoàn thành khóa học theo nhóm", fontweight="bold")
ax3.tick_params(axis="x", labelsize=8)
plt.setp(ax3.get_xticklabels(), rotation=20, ha="right")

# Biểu đồ 4: Weekly visits theo nhóm
ax4 = axes[1, 0]
means_visits = [df[df["user_type"] == g]["weekly_visits"].mean() for g in group_order]
bars2 = ax4.barh([LABEL_MAP[g] for g in group_order], means_visits,
                  color=[COLOR_MAP[g] for g in group_order],
                  edgecolor="white", linewidth=0.8)
for bar, val in zip(bars2, means_visits):
    ax4.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
             f"{val:.1f}", va="center", fontsize=9, fontweight="bold")
ax4.set_xlabel("Số lần truy cập trung bình / tuần")
ax4.set_title("Tần suất truy cập theo nhóm", fontweight="bold")
ax4.tick_params(axis="y", labelsize=9)

# Biểu đồ 5: Scatter — giờ học vs completion
ax5 = axes[1, 1]
for utype, group in df.groupby("user_type"):
    ax5.scatter(group["study_hours_total"], group["course_completion_pct"],
                color=COLOR_MAP[utype], alpha=0.5, s=25,
                label=LABEL_MAP[utype])
ax5.set_xlabel("Tổng giờ học")
ax5.set_ylabel("Hoàn thành (%)")
ax5.set_title("Giờ học vs Mức hoàn thành", fontweight="bold")
ax5.legend(fontsize=7, loc="lower right")

# Đánh dấu vùng outlier
ax5.axvline(50, color="#EF9F27", linestyle=":", linewidth=1.2, alpha=0.7)
ax5.text(51, 5, "Outlier\n(>50h)", fontsize=8, color="#EF9F27")
# Biểu đồ 6: Xu hướng hoạt động theo thời gian đăng ký
ax6 = axes[1, 2]
bins_reg = [0, 3, 6, 9, 12, 18]
labels_reg = ["0–3 tháng", "3–6 tháng", "6–9 tháng", "9–12 tháng", "12–18 tháng"]
df["reg_group"] = pd.cut(df["reg_months_ago"], bins=bins_reg, labels=labels_reg)
active_rate = df.groupby("reg_group", observed=True)["is_active"].mean() * 100
convert_rate = df.groupby("reg_group", observed=True)["purchased_premium"].mean() * 100

ax6.plot(labels_reg, active_rate.values, "o-", color="#378ADD",
         linewidth=2, markersize=6, label="Tỉ lệ còn hoạt động (%)")
ax6.plot(labels_reg, convert_rate.values, "s--", color="#639922",
         linewidth=2, markersize=6, label="Tỉ lệ đã mua khóa (%)")
ax6.set_ylabel("Tỉ lệ (%)")
ax6.set_title("Xu hướng theo thời gian đăng ký", fontweight="bold")
ax6.legend(fontsize=9)
ax6.tick_params(axis="x", labelsize=8)
plt.setp(ax6.get_xticklabels(), rotation=15, ha="right")

plt.tight_layout(pad=2.5)
plt.savefig("learnx_giai_doan_1.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✅ Đã lưu biểu đồ: learnx_giai_doan_1.png")

# BƯỚC 5: PHÁT HIỆN HÀNH VI BẤT THƯỜNG
print("\n\n🔍 BƯỚC 4: PHÁT HIỆN HÀNH VI BẤT THƯỜNG (OUTLIERS)")
print("-" * 40)

# Super learners
super_learners = df[df["study_hours_total"] > 50][
    ["user_id", "study_hours_total", "weekly_visits", "course_completion_pct", "purchased_premium"]
].sort_values("study_hours_total", ascending=False)
print(f"\n  📌 Super Learners (học > 50 giờ): {len(super_learners)} người")
print(super_learners.to_string(index=False))

# Ghost users đăng ký nhiều nhưng không học
ghost_users = df[(df["user_type"] == "ghost") & (df["courses_enrolled"] >= 3)]
print(f"\n  📌 Ghost users đăng ký ≥ 3 khóa nhưng không học: {len(ghost_users)} người")
print(f"     Giờ học trung bình: {ghost_users['study_hours_total'].mean():.1f}h")
print(f"     Số khóa đăng ký TB: {ghost_users['courses_enrolled'].mean():.1f} khóa")

# Chi tiêu bất thường (mua khóa nhưng không học)
passive_buyers = df[(df["purchased_premium"] == 1) & (df["study_hours_total"] < 5)]
print(f"\n  📌 Người mua khóa nhưng học < 5 giờ: {len(passive_buyers)} người")

# BƯỚC 6: INSIGHTS & KẾT LUẬN
print("\n\n💡 BƯỚC 5: INSIGHTS CHO ĐỘI SẢN PHẨM")
print("-" * 40)

total = len(df)
ghost_pct    = len(df[df["user_type"] == "ghost"]) / total * 100
churn_pct    = len(df[df["user_type"] == "churned"]) / total * 100
free_pct     = len(df[df["user_type"] == "active_free"]) / total * 100
conv_pct     = len(df[df["user_type"] == "converter"]) / total * 100
super_pct    = len(df[df["user_type"] == "super_learner"]) / total * 100

print(f"""
  [1] 🔴 GHOST USERS ({ghost_pct:.1f}%): Đăng ký nhưng hầu như không học.
→ Gợi ý: Gửi email kích hoạt, cải thiện onboarding sau đăng ký.

  [2] 🟡 CHURNED ({churn_pct:.1f}%): Rời bỏ sau vài tuần, hoàn thành < 15%.
       → Gợi ý: Phân tích điểm rời bỏ cụ thể, gửi thông báo nhắc nhở.

  [3] 🔵 ACTIVE FREE ({free_pct:.1f}%): Học tích cực nhưng chưa mua.
       → Gợi ý: Nhóm tiềm năng convert — thử upsell sau khi hoàn thành 50%.

  [4] 🟢 CONVERTER ({conv_pct:.1f}%): Học nhiều, hoàn thành cao, đã mua khóa nâng cao.
       → Gợi ý: Nghiên cứu hành vi để nhân rộng mô hình.

  [5] 🟠 SUPER LEARNER ({super_pct:.1f}%): Outlier tích cực — học 60–90 giờ.
       → Gợi ý: Mời tham gia chương trình ambassador hoặc mentor.
""")

print("=" * 60)
print("  ✅ HOÀN THÀNH GIAI ĐOẠN 1 — Sẵn sàng sang Giai đoạn 2")
print("=" * 60)
