# This project should:
- побудувати систему AI-agent, здатну орієнтуватися у великому, шумному та реалістичному IT-корпусі з DOU.ua. 
- потрібно навчити ШІ-агента знаходити релевантні джерела та давати точні короткі відповіді на три atomic claim prompts для кожного питання
- орієнтоване на practical agentic AI workflows

# Goal:
- спроєктувати End-to-End RAG пайплайн, здатний до точного пошуку та синтезу відповідей. 
- На основі вхідного запиту система має:
   - Ідентифікувати найрелевантніші першоджерела серед 3 851 докуметів, відсікаючи нерелевантні гілки дискусій
   - На базі знайденого контексту сформувати три відповіді (c1, c2, c3) на уточнювальні підпитання

  Важливо: Кожна claim-відповідь має бути максимально лаконічною: одним словом, одним числом, роком або прізвищем (регістр не має значення)


# Склад та структура корпусу
Корпус містить матеріали DOU: аналітичні статті, інтерв'ю та лонгріди з високою щільністю фактів.
- Обсяг: 3 851 стаття.
- Ключові поля:
  - url — ідентифікатор для перевірки у Submission.
  - text — повний текстовий контент матеріалу.

# Артефакти для розробки та тестування
- example_questions.jsonl: Публічні приклади для калібрування рішень. Містять еталонні відповіді (sub_answers) та правильні лінки (gt_urls) для локальної валідації вашого пайплайну.
- test_questions.jsonl: Фінальний пул питань для Leaderboard. Кожен об'єкт містить вхідний запит (question) та три цільові підпитання (subquestions), на які агент має знайти відповіді в корпусі.

Важливо Усі URL у датасеті є канонічними. 
Для успішного заліку в Evaluation ваш Retrieval має повертати посилання у форматі, ідентичному до значень у полі url відповідних JSONL-файлів.


# Can use:

- python 
- API for embedding, and another LLM task if needed. 
- Data of result embedding must be stored locally once for reuse.
- Can use Notebook file .ipynb for create a project for later run on Google Colab or Kaggle. 

# Examples of files:
## dou_articles.jsonl
```json lines
{"url": "https://dou.ua/lenta/articles/1-2-3-techno-chaplinsky/", "title": "Про культуру передачі знань, українську мову, Elasticsearch та мотивацію | Дмитро Чаплинський", "stats": {"pageviews": "1760", "date": "21 червня 2024, 9:48", "likes": "0", "stars": "0"}, "author": {"name": "Олександр Соловйов", "profile_url": "https://dou.ua/users/piranha/", "role": "Podcaster вDOU/1-2-3 Techno", "company": "", "company_url": "", "avatar_url": "https://s.dou.ua/img/avatars/25x25_avatar512_EBx8MKF.jpg"}, "text": "Про культуру передачі знань, українську мову, Elasticsearch та мотивацію | Дмитро Чаплинський\nУ дванадцятому випуску подкасту1-2-3 Technoпоговорили з Дмитром Чаплинським про культуру передачі знань в стартапах та великих компаніях, пошук мотивації, правильне делегування та вихід за межі стандартних рішень.\nГість —Дмитро Чаплинський, програміст, розробник, співзасновник lang-uk та «Канцелярської сотні»Ведучий —Саня Соловйов, Senior-розробник у Metabase, ex CTO Kasta.\n👉 Підписуйтеся і слухайте нас на всіх платформах:iTunes,SoundCloud,Google Podcast,RSS.\nУ випуску обговорюємо:\n00:00Інтро05:23Хто творить революцію?31:58Як впав Facebook39:13Як в Elasticsearch з’явилась підтримка української мови52:45Про власний модульний синтезатор\nВсе про українське ІТ в телеграмі — підписуйтеся на канал DOU\nТеми:1-2-3 techno,Facebook,fail,YouTube,відео,технології"}
```
## example_questions.jsonl
```json lines
{"question_id": "ex_000", "question": "Як стати PM в IT з різним бекграундом і як це впливає на розвиток?", "gt_urls": ["https://dou.ua/lenta/articles/pm-career/", "https://dou.ua/lenta/articles/manager-career-scale/", "https://dou.ua/lenta/articles/technical-project-manager-skills/"], "subquestions": {"c1": "З якої сфери прийшов перший автор?", "c2": "Ким працював другий автор до менеджменту?", "c3": "В якій компанії стартував другий автор?"}, "sub_answers": {"c1": "банківська", "c2": "розробник", "c3": "globallogic"}}
{"question_id": "ex_001", "question": "Як опенсорс та Stack Overflow допомагають розробникам з аутсорсу в кар'єрі та наймі?", "gt_urls": ["https://dou.ua/lenta/articles/open-source-in-ukraine/", "https://dou.ua/lenta/articles/why-you-need-open-source-world/", "https://dou.ua/lenta/articles/ukrainian-contributors-stack-overflow/"], "subquestions": {"c1": "Яку соцмережу може замінити репутація в опенсорсі?", "c2": "Який етап найму дозволяє пропустити репутація на Stack Overflow?", "c3": "В яку компанію запросили автора Leaflet за опенсорс?"}, "sub_answers": {"c1": "linkedin", "c2": "співбесіда", "c3": "mapbox"}}
{"question_id": "ex_002", "question": "Які основні труднощі виникають при міграції на безсерверні мікросервіси AWS у 2024 році?", "gt_urls": ["https://dou.ua/lenta/articles/microservice-for-pushes/", "https://dou.ua/lenta/articles/moving-to-aws/", "https://dou.ua/lenta/articles/aws-symfony/"], "subquestions": {"c1": "Який сервіс AWS зберігає статичні файли?", "c2": "Який сервіс AWS автоматизує розгортання PHP?", "c3": "Який сервіс AWS запускає безсерверні функції?"}, "sub_answers": {"c1": "s3", "c2": "beanstalk", "c3": "lambda"}}
```
## test_questions.jsonl
```json lines
{"question_id": "q_000", "question": "What are the main barriers to scaling and exporting Ukrainian defense tech?", "lang": "en", "subquestions": {"c1": "What official ban exists on exporting Ukrainian defense products?", "c2": "How many millions in foreign investment has the Ukrainian defense industry attracted?", "c3": "What is the profit margin percentage for state defense procurement?"}}
{"question_id": "q_001", "question": "Які ролі виконують айтівці в ЗСУ та чи легше тепер отримати роботу за фахом?", "lang": "uk", "subquestions": {"c1": "Яка ІТ-роль найпоширеніша серед мобілізованих за останні пів року?", "c2": "Яка частка айтівців за останні пів року одразу отримала ІТ-посаду?", "c3": "Як змінилася частка отримання ІТ-ролей одразу порівняно з 2022 роком?"}}
{"question_id": "q_002", "question": "Як культурні особливості українських розробників впливають на співпрацю із західними замовниками?", "lang": "uk", "subquestions": {"c1": "Який негативний стереотип про Україну мають іноземні клієнти?", "c2": "Чию теорію культурних вимірів згадують для порівняння менталітетів?", "c3": "Який європейський регіон є пріоритетним ринком для Beetroot?"}}
{"question_id": "q_003", "question": "Як програмістам уникнути проблем із зором, спиною та нервами через сидячу роботу?", "lang": "uk", "subquestions": {"c1": "Який спосіб життя є головним фактором ризику для зору?", "c2": "Яка активність рекомендована для профілактики проблем зі спиною?", "c3": "Який симптом часто вказує на нервові розлади у фахівців?"}}
```

sample_submission.csv
```csv
question_id,source_urls,c1,c2,c3
q_001,https://dou.ua/lenta/articles/java-salary-2023/|https://dou.ua/forums/topic/41200/,SwiftData,2023,15
q_002,https://dou.ua/forums/topic/12345/,Kyiv,2024,7
q_003,https://dou.ua/lenta/articles/example/,Docker,5,Ubuntu
```