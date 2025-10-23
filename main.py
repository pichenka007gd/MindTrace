#!/usr/bin/env python3
import os
from typing import List, Dict, Any
from src.bubbles import generate_bubbles
from src.trace import est_tokens

# ====== настройки ======
JSON_PATH = "result.json"
OUT_FOLDER = "chace"
MAX_TOKENS = 64_000
SESSION_GAP_SECONDS = 60 * 60 * 24  # 1 день

def main():
    os.makedirs(OUT_FOLDER, exist_ok=True)

    # ====== генерируем пузыри ======
    bubbles = generate_bubbles(
        json_path=JSON_PATH,
        out_folder=OUT_FOLDER,
        max_tokens=MAX_TOKENS,
        session_gap_seconds=SESSION_GAP_SECONDS
    )

    # ====== формируем батчи по токенам ======
    batches: List[List[Dict[str, Any]]] = []
    cur_batch: List[Dict[str, Any]] = []
    cur_tokens = 0
    total_tokens_est = 0

    for b in bubbles:
        bubble_text = b["text"] + "\n"
        bubble_tokens = est_tokens(bubble_text)
        total_tokens_est += bubble_tokens

        if cur_tokens + bubble_tokens > MAX_TOKENS:
            if cur_batch:
                batches.append(cur_batch)
            cur_batch = [b]
            cur_tokens = bubble_tokens
        else:
            cur_batch.append(b)
            cur_tokens += bubble_tokens

    if cur_batch:
        batches.append(cur_batch)

    print(f"Всего батчей: {len(batches)}")
    print(f"Примерное общее количество токенов: {total_tokens_est}")

    all_summaries = []

    # ====== обработка каждого батча ======
    for idx, batch in enumerate(batches, start=1):
        batch_text = "\n\n".join([b["text"] for b in batch])
        
        # Сохраняем батч в файл
        batch_fname = os.path.join(OUT_FOLDER, f"batch_{idx}_input.txt")
        with open(batch_fname, "w", encoding="utf-8") as f:
            f.write(batch_text)
        
        print()
        print(f"БАТЧ {idx} из {len(batches)}")
        print()
        print(f"Батч сохранен в: {batch_fname}")
        print(f"Размер батча: ~{est_tokens(batch_text)} токенов")

        print()
        print()

        print(f"БАТЧ {idx} из {len(batches)}")

        print(f"\nСистемный промпт для LLM:")
        print("Ты — профессиональный психолог. По предоставленным сообщениям дай краткую выжимку:")
        print("1. Что произошло (несколько предложений)")
        print("2. Кратко настроение партнеров")
        print("3. Кто активен, кто пассивен (по ситуации)")
        print("4. Взаимодействие партнеров")
        print("5. Напиши номера интересных пузырей на которые нужно обратить внимание, перечитать и подумать над этим")

        print("Верни результат в понятной форме, вместе с датами, чтобы потом можно было собрать общий анализ.")
        print()
        # Ждем ввод ответа от пользователя
        print(f"\nОтправьте этот батч в LLM и введите ответ ниже.")
        print("Введите ответ (для завершения ввода на пустой строке введите 'END'):")
        
        response_lines = []
        while True:
            try:
                line = input()
                if line.strip() == 'END':
                    break
                response_lines.append(line)
            except EOFError:
                break
        
        response_text = '\n'.join(response_lines)
        
        # Сохраняем ответ
        response_fname = os.path.join(OUT_FOLDER, f"batch_summary_{idx}.txt")
        with open(response_fname, "w", encoding="utf-8") as f:
            f.write(response_text)
        
        all_summaries.append(response_text)
        print(f"Ответ для батча {idx} сохранен в: {response_fname}")

    # ====== финальный анализ ======
    if all_summaries:
        print()
        print("ФИНАЛЬНЫЙ АНАЛИЗ")
        print()
        
        combined_text = "\n\n".join(all_summaries)
        final_fname_input = os.path.join(OUT_FOLDER, "final_analysis_input.txt")
        
        # Сохраняем объединенные summary для финального анализа
        with open(final_fname_input, "w", encoding="utf-8") as f:
            f.write(combined_text)
        
        print(f"Все summary объединены и сохранены в: {final_fname_input}")

        print()
        print(f"\nСистемный промпт для финального анализа:")
        print("Ты — эксперт-психолог. На основании списка кратких выжимок событий собери полные психологические портреты личностей:")
        print("1. История союза, взлеты и падения")
        print("2. Подробные психологические портреты каждого партнера")
        print("3. Взаимоотношения между партнерами")
        print("4. Чем они занимаются и чем им лучше заниматься")
        print("5. Рекомендации по взаимодействию и развитию отношений")
        print("Отдавай результат в читабельной, интересной и серьёзной форме.")
        print()
        
        # Ждем ввод финального ответа
        print(f"\nОтправьте объединенные summary в LLM для финального анализа и введите ответ ниже.")
        print("Введите финальный ответ (для завершения ввода на пустой строке введите 'END'):")
        
        final_response_lines = []
        while True:
            try:
                line = input()
                if line.strip() == 'END':
                    break
                final_response_lines.append(line)
            except EOFError:
                break
        
        final_response_text = '\n'.join(final_response_lines)
        
        # Сохраняем финальный результат
        final_fname = os.path.join(OUT_FOLDER, "combined_summary.txt")
        with open(final_fname, "w", encoding="utf-8") as f:
            f.write(final_response_text)
        
        print(f"\nГотово! Финальный психологический анализ сохранен в: {final_fname}")
        print(f"Все промежуточные файлы сохранены в папке: {OUT_FOLDER}")

if __name__ == "__main__":
    main()