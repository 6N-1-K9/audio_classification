with open(ROOT / "reports" / "05_v3_tuning_report.md", "w", encoding="utf-8") as file:
    file.write("\n\n".join(report) + "\n")
print(f"отчёт записан: reports/05_v3_tuning_report.md ({len(report)} блоков)")
