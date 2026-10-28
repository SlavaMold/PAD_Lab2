# Проверка недостаточных данных

Проверка отказов на выбранных вопросах. Не оценка Faithfulness или истинности всех ответов.

- questions: 7
- completed: 7
- errors: 0
- positive: 2
- negative: 5
- correct_refusals: 5
- unsafe_answers: 0
- false_refusals: 0
- refusal_recall: 1.0
- false_refusal_rate: 0.0
- answerability_accuracy: 1.0

answerability_accuracy проверяет только ответ/отказ, не правильность содержания.
Положительные ответы следует отдельно оценить по expected_answer и цитатам.
Выборка для разработки защиты; после настройки нужен независимый test-набор.
