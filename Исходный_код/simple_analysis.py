"""
Индивидуальное задание «SimpleAnalysis»
Анализ случайного набора целых чисел с визуализацией и формированием DataFrame.
"""

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ────────────────────────────────────────────────────────────
#  Вспомогательные функции для красивого консольного вывода
# ────────────────────────────────────────────────────────────

def separator(char='─', width=60):
    """Рисует горизонтальную разделительную линию заданной ширины."""
    print(char * width)


def header(text, width=60):
    """Печатает заголовок блока, обрамлённый рамкой из символов."""
    border = '═' * width
    print(f"\n╔{border}╗")
    # Центрируем текст внутри рамки
    padded = text.center(width)
    print(f"║{padded}║")
    print(f"╚{border}╝\n")


def info_line(label, value):
    """Выводит строку вида «Метка .............. Значение»."""
    # Фиксированная ширина метки — 42 символа, заполнитель — точки
    dots = '.' * max(2, 44 - len(label))
    print(f"  {label} {dots} {value}")


# ────────────────────────────────────────────────────────────
#  Математическое округление до сотен (банковское не подходит)
# ────────────────────────────────────────────────────────────

def math_round_to_hundreds(x):
    """
    Округляет число до ближайшей сотни по классическому
    математическому правилу: при дробной части ровно 50
    округляем вверх (в сторону от нуля), а не к чётному.
    Пример: 250 → 300, -250 → -300, 349 → 300, 351 → 400.
    """
    # Делим на 100, округляем math.floor(x + 0.5) — и обратно
    if x >= 0:
        return int(math.floor(x / 100.0 + 0.5)) * 100
    else:
        return -int(math.floor(-x / 100.0 + 0.5)) * 100


# ────────────────────────────────────────────────────────────
#  1. Генерация набора данных
# ────────────────────────────────────────────────────────────

header("ГЕНЕРАЦИЯ НАБОРА ДАННЫХ")

# Фиксируем seed для воспроизводимости результатов
rng = np.random.default_rng(seed=2062026)

# 1000 случайных целых чисел в диапазоне [-10000; 10000]
raw_numbers = rng.integers(low=-10000, high=10001, size=1000)

# Формируем объект Series с понятным именем
dataset = pd.Series(raw_numbers, name='RandomValues')

print(f"  Тип объекта ............. {type(dataset).__name__}")
print(f"  Длина ряда .............. {dataset.size} элементов")
print(f"  Диапазон генерации ...... [-10 000 ; 10 000]")
print(f"  Первые 8 значений ...... {list(dataset.head(8))}")


# ────────────────────────────────────────────────────────────
#  2. Расчёт числовых характеристик
# ────────────────────────────────────────────────────────────

header("ЧИСЛОВЫЕ ХАРАКТЕРИСТИКИ")

# Минимум
val_min = dataset.min()
info_line("Минимальное значение", val_min)

# Максимум
val_max = dataset.max()
info_line("Максимальное значение", val_max)

# Сумма элементов
val_sum = dataset.sum()
info_line("Сумма всех элементов", val_sum)

# Среднеквадратическое отклонение (ddof=0 — генеральная совокупность)
val_std = dataset.std(ddof=0)
info_line("Среднекв. отклонение (σ)", round(val_std, 4))

# Количество повторяющихся значений:
# считаем те значения, которые встречаются больше одного раза
counts = dataset.value_counts()                     # частота каждого уникального элемента
duplicated_mask = counts[counts > 1]                # оставляем только повторяющиеся
num_duplicated_values = duplicated_mask.shape[0]     # сколько различных значений повторяется
total_duplicated_entries = duplicated_mask.sum()      # суммарное кол-во «дублирующих» записей

info_line("Уникальных значений", counts.shape[0])
info_line("Повторяющихся значений", num_duplicated_values)
info_line("Записей-дубликатов (всего)", total_duplicated_entries)

separator()

# Дополнительная статистика — для полноты картины
val_mean = dataset.mean()
val_median = dataset.median()
info_line("Среднее арифметическое", round(val_mean, 4))
info_line("Медиана", val_median)


# ────────────────────────────────────────────────────────────
#  3. Визуализация: линейный график исходного ряда
# ────────────────────────────────────────────────────────────

header("ЛИНЕЙНЫЙ ГРАФИК (исходный ряд)")

fig1, ax1 = plt.subplots(figsize=(12, 5))

# Рисуем линию с полупрозрачной заливкой под кривой
ax1.plot(
    dataset.index, dataset.values,
    linewidth=0.6, color='#2E86C1', alpha=0.85,
    label='Исходный ряд'
)
ax1.fill_between(
    dataset.index, dataset.values, 0,
    color='#AED6F1', alpha=0.25
)

# Горизонтальная пунктирная линия на уровне среднего
ax1.axhline(y=val_mean, linestyle='--', linewidth=1,
            color='#E74C3C', label=f'Среднее = {val_mean:.1f}')

ax1.set_title('Линейный график случайного набора данных', fontsize=14, pad=12)
ax1.set_xlabel('Порядковый номер наблюдения', fontsize=11)
ax1.set_ylabel('Значение', fontsize=11)
ax1.legend(loc='upper right', fontsize=10)
ax1.grid(axis='y', linestyle=':', alpha=0.5)

plt.tight_layout()
fig1.savefig('line_chart_original.png', dpi=150)
plt.close(fig1)
print("  Сохранено → line_chart_original.png")


# ────────────────────────────────────────────────────────────
#  4. Визуализация: гистограмма (округление до сотен)
# ────────────────────────────────────────────────────────────

header("ГИСТОГРАММА (округление до сотен)")

# Применяем математическое округление к каждому элементу
rounded_values = dataset.apply(math_round_to_hundreds)

# Считаем частоту каждого значения (уже кратного 100)
freq = rounded_values.value_counts().sort_index()

fig2, ax2 = plt.subplots(figsize=(14, 5))

# Прямоугольная гистограмма — столбцы по значениям, округлённым до сотен
bar_colors = ['#27AE60' if v >= 0 else '#C0392B' for v in freq.index]
ax2.bar(
    freq.index, freq.values,
    width=80, color=bar_colors, edgecolor='#2C3E50',
    linewidth=0.3, alpha=0.82
)

ax2.set_title('Гистограмма (значения округлены до сотен)', fontsize=14, pad=12)
ax2.set_xlabel('Значение (×100)', fontsize=11)
ax2.set_ylabel('Частота', fontsize=11)
ax2.grid(axis='y', linestyle=':', alpha=0.5)

plt.tight_layout()
fig2.savefig('histogram_rounded.png', dpi=150)
plt.close(fig2)
print("  Сохранено → histogram_rounded.png")


# ────────────────────────────────────────────────────────────
#  5. Формирование DataFrame
# ────────────────────────────────────────────────────────────

header("ФОРМИРОВАНИЕ DATAFRAME")

# Исходные данные — первый столбец
col_original = dataset.values.copy()

# Сортировка по возрастанию — второй столбец
col_ascending = np.sort(dataset.values)

# Сортировка по убыванию — третий столбец
col_descending = col_ascending[::-1].copy()

# Собираем всё в единый DataFrame
analysis_df = pd.DataFrame({
    'Original':   col_original,
    'Ascending':  col_ascending,
    'Descending': col_descending
})

# Печатаем начало и конец таблицы, чтобы не забивать консоль
print("  Размерность таблицы:", analysis_df.shape)
separator()
print(analysis_df.head(10).to_string(index=True))
separator()
print("  ... (пропущено 980 строк) ...")
separator()
print(analysis_df.tail(10).to_string(index=True))

# Сохраняем DataFrame в CSV для последующего использования
csv_path = 'analysis_dataframe.csv'
analysis_df.to_csv(csv_path, index_label='Index')
print(f"\n  DataFrame сохранён → {csv_path}")


# ────────────────────────────────────────────────────────────
#  6. Совмещённый график: возрастание + убывание
# ────────────────────────────────────────────────────────────

header("ГРАФИКИ СОРТИРОВОК (на одном полотне)")

fig3, ax3 = plt.subplots(figsize=(12, 6))

# Общая ось X — номер позиции от 0 до 999
positions = np.arange(len(col_ascending))

# Линия возрастания — тёплый оттенок
ax3.plot(
    positions, col_ascending,
    linewidth=1.2, color='#E67E22',
    label='По возрастанию'
)

# Линия убывания — холодный оттенок
ax3.plot(
    positions, col_descending,
    linewidth=1.2, color='#8E44AD',
    label='По убыванию'
)

# Точка пересечения двух кривых — визуальный акцент
cross_idx = len(col_ascending) // 2
ax3.plot(cross_idx, col_ascending[cross_idx], 'o',
         markersize=7, color='#2C3E50', zorder=5)
ax3.annotate(
    f'Пересечение ≈ {col_ascending[cross_idx]}',
    xy=(cross_idx, col_ascending[cross_idx]),
    xytext=(cross_idx + 80, col_ascending[cross_idx] + 1500),
    fontsize=9,
    arrowprops=dict(arrowstyle='->', color='#2C3E50'),
    color='#2C3E50'
)

ax3.set_title('Отсортированные значения: возрастание и убывание', fontsize=14, pad=12)
ax3.set_xlabel('Позиция в отсортированном ряду', fontsize=11)
ax3.set_ylabel('Значение', fontsize=11)
ax3.legend(loc='center right', fontsize=11)
ax3.grid(linestyle=':', alpha=0.4)

plt.tight_layout()
fig3.savefig('sorted_combined_chart.png', dpi=150)
plt.close(fig3)
print("  Сохранено → sorted_combined_chart.png")


# ────────────────────────────────────────────────────────────
#  Итоговая сводка
# ────────────────────────────────────────────────────────────

header("РАБОТА ЗАВЕРШЕНА")
print("  Созданные файлы:")
print("    1) line_chart_original.png   — линейный график")
print("    2) histogram_rounded.png     — гистограмма")
print("    3) sorted_combined_chart.png — совмещённый график")
print("    4) analysis_dataframe.csv    — таблица DataFrame\n")
