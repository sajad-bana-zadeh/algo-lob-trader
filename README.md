
````markdown
# 🧠 Algo-LOB
**Algo-LOB** یک پلتفرم شبیه‌سازی، بک‌تست، و پژوهش در مورد معاملات الگوریتمی مبتنی بر *Limit Order Book* است.  
این پروژه برای توسعه و ارزیابی استراتژی‌های **market-making**، **taker/maker execution**، و **RL-based trading agents** طراحی شده است.

---

## 🚀 قابلیت‌ها

### 🔧 موتور شبیه‌سازی (Matching Engine)
- پیاده‌سازی واقعی **price–time priority**
- پشتیبانی از **TIF**‌ها: `GTC`, `IOC`, `FOK`
- صف‌بندی سفارش‌ها و موقعیت کاربر در صف (`queue position`)
- کنترل **maker/taker ownership**
- **Slippage**, **market impact**, و **maker/taker fees/rebates**

### 💹 تحلیل و ارزیابی
- محاسبه‌ی دقیق **P&L**, **VWAP**, **turnover**, **Sharpe**, **Sortino**, **hit-rate**
- ثبت لاگ کامل معاملات (`trades.csv`)
- تولید **report.pdf** چندصفحه‌ای شامل نمودار equity curve، توزیع بازده، و جدول متریک‌ها
- پشتیبانی از چند سناریو:
  - `normal`
  - `spoof`
  - `depth_collapse`
  - `vol_spike`
  - `multi_agent`

### 🤖 استراتژی‌ها و هوش مصنوعی
- استراتژی نمونه‌ی **maker-seeking** با:
  - bias از سیگنال‌های *microprice* و *order imbalance*
  - استفاده از **Dropout predictor** برای پیش‌بینی با عدم‌قطعیت
  - استفاده از **TCN predictor** آموزش‌دیده روی داده‌های شبیه‌سازی‌شده
- عامل **RL (PPO)** برای آموزش خودکار از محیط

### ⚙️ ویژگی‌های جانبی
- **Feature Store** شامل: `multi_level_imbalance`, `OFI`, `depth_decay`, `rolling_vol`
- **Grid Search + Leaderboard** برای مقایسه‌ی پارامترها در سناریوهای مختلف
- **Jupyter Notebooks** برای تحلیل تعاملی:
  - `LOB_Report_Explorer.ipynb` → اکسپلور گزارش و نمودارها  
  - `LOB_Run_All.ipynb` → اجرای خودکار کل فرایند

---

## 🧩 ساخت و نصب

### 1️⃣ پیش‌نیازها
- Python ≥ 3.10  
- pip, make, git

### 2️⃣ نصب محلی
```bash
git clone https://github.com/yourname/Algo-LOB.git
cd Algo-LOB
make setup
````

---

## 🐳 اجرای Docker

### 1️⃣ ساخت ایمیج

```bash
docker build -t algo-lob .
```

### 2️⃣ اجرای کانتینر

```bash
docker run -it --rm -v $(pwd):/app algo-lob bash
```

### 3️⃣ اجرای پروژه داخل Docker

```bash
python run_all.py
```

---

## 🧠 نحوه‌ی کار و اجرا

### اجرای کل فرایند (یک‌مرحله‌ای)

```bash
python run_all.py
```

این دستور مراحل زیر را انجام می‌دهد:

1. آموزش **Tiny TCN predictor**
2. اجرای بک‌تست برای تمام سناریوها
3. ساخت گزارش تجمیعی `report/report.pdf`
4. اجرای Grid Search و ساخت `leaderboard.csv`

### اجرای از طریق نوت‌بوک

* باز کن: `LOB_Run_All.ipynb` → اجرای تمام مراحل
* باز کن: `LOB_Report_Explorer.ipynb` → تحلیل گزارش‌ها و نمودارها

---

## 🧪 تست‌ها

### اجرای تست‌های واحد

```bash
pytest -q
```

پوشش تست:

* رفتار **IOC/FOK**
* اثر **slippage** و **fees** روی P&L
* صحت محاسبات microstructure

---

## 📊 خروجی‌ها

| فایل / پوشه                   | توضیح                                               |
| ----------------------------- | --------------------------------------------------- |
| `report/report.pdf`           | گزارش تجمیعی شامل equity curve، returns، و متریک‌ها |
| `report/<scenario>/`          | خروجی هر سناریو جداگانه                             |
| `report/grid/leaderboard.csv` | نتایج گرید برای مقایسهٔ پارامترها                   |
| `models/model_tcn.pth`        | مدل آموزش‌دیدهٔ TCN                                 |
| `trades.csv`                  | لاگ کامل معاملات با جزئیات maker/taker و کارمزدها   |

---

## 📈 نمودارها و تحلیل‌ها

نمونه‌ی خروجی‌ها در `report/report.pdf`:

* **Equity Curve** در تمام سناریوها
* **Returns Histogram**
* **Sharpe/Sortino Summary**
* **Trade Summary Table (VWAP/Turnover/Maker–Taker)**

---

## 🧮 ساختار پروژه

```
src/
 ├─ sim/          ← موتور شبیه‌سازی و محیط
 ├─ strategy/     ← استراتژی‌ها (Maker-seeking, RL, ...)
 ├─ models/       ← پیش‌بین‌ها (Dropout, TCN, PPO)
 ├─ eval/         ← بک‌تست، گزارش، متریک‌ها
 ├─ features/     ← feature store میکروساختار
 └─ tools/        ← ابزار گرید و تحلیل
```

---

## 🤝 مشارکت

پذیرای Pull Requestها برای افزودن:

* استراتژی‌های جدید (signal-based, reinforcement learning)
* مدل‌های یادگیری عمیق برای پیش‌بینی microprice
* ابزارهای visualization پیشرفته‌تر

---

## 📜 لایسنس

این پروژه تحت مجوز **GNU General Public License v3.0 (GPLv3)** منتشر شده است.

