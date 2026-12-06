# Данные занятия 14: трекинг и поиск

Собственная процедурная синтетика курса, seed=14. Полностью офлайн: сеть, камера,
внешние датасеты и материалы другого репозитория не нужны. Источник — `../make.py`.
Плакаты и цветовой пример адаптированы из открытых демо L14 (02/07/08);
ролик двух целей расширен до 40 кадров относительно демо 04.

В Jupyter данные создаются в памяти `make_scene()`. Для экспорта из каталога лабы:

```powershell
python make.py --output data
```

Используйте Python окружения курса: `opencv-contrib-python==4.14.0.94`.
Скрипт создаёт `scene.npz` (без pickle) и `manifest.json` с формами, dtype и суммами.
Архив использует фиксированные ZIP timestamps. Его SHA-256 относится к байтам файла;
суммы массива ниже — SHA-256 сырых C-order байтов (shape/dtype указаны в manifest).
На иной сборке OpenCV извлечение SIFT может отличаться: не подменяйте контрольные суммы.

## Состав и границы измерений

- `color_frames/color_gt`: 40 кадров с растущей эллиптической целью, BGR uint8.
- `frames/boxes_gt/visible`: 40 кадров, два постоянных размера, пропуск t=7,8 у цели 0.
  GT — xywh физических целей. При пересечении HSV-компоненты сливаются; прогноз
  не считается измерением. GT не передаётся трекеру.
- `train_images/train_desc`: шесть отдельных плакатов и готовые SIFT-дескрипторы.
- `database`: семь изображений; 0 — положительный, 1–5 — отвлекающие, 6 — перестановка 0.
- `query`, `foreign`, `blank`: перспективный положительный, чужой текстурный, пустой запрос.
- `*_xy/*_desc`: координаты и SIFT float32 (N,128), согласованные по индексам.
- `query_H`: известное преобразование database[0] → query только для независимой проверки.
  `permutation` описывает перестановку 16 блоков, не используется при поиске.
- Обучение словаря — только на train_desc; IDF — только по базе. Запрос не обучает модель.

Это стенд для понимания ассоциации и геометрии поиска плоского экземпляра;
он не оценивает качество на естественном видео, Oxford Buildings или категориях объектов.
Данные воспроизводятся локально, сгенерированные бинарные файлы в Git не требуются.

## Измеренные SHA-256

| Файл | SHA-256 |
|---|---|
| manifest.json | `baa73a0e61842b18e8144793ae157b41a7f5a60a99484f4c79827413172af248` |
| scene.npz | `e057ac1e4931d4276c75cc4b765d3a5cec2191abbb47289741664fc7d7c4bc2f` |

| Массив | SHA-256 C-order |
|---|---|
| blank | `72045233810e6628dc59dd614b74bcc0fd7697532662c5e7f81519e03ca54a86` |
| blank_desc | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| blank_xy | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| boxes_gt | `d39b7cba38cdfec007a7cc75508cc1d0180edd603c43c82dcc001867ffa4cdaa` |
| color_frames | `6c9224257378acdfad8f98c38d23b40c3184ba8adea7cdc65e8da331131d2d5f` |
| color_gt | `7d791e75069f724faaf632cc0054f00488e1b38fd3a4b2188c00e76fdaf11093` |
| database | `3cddc338c53f6aac9fcea2aea6d09de7d7eea3b21f2146e87f03f4a0193c72d7` |
| db0_desc | `9c0885783237783013a68e64ec3bea4405b7fb4a0d5ef315661efda4be5aecf9` |
| db0_xy | `5f15f07deb510f33200fcfedd00a95cf3a25cf20d84c92492cf4778afca465a9` |
| db1_desc | `96013011f8a476842ef27c5baae8e1337e8c5167c020237448e6dba3128aca8b` |
| db1_xy | `e5c57cef83e9cf52ae132cc549601ff15b8f0ed5652ea9729c2bb0bb602bbe13` |
| db2_desc | `c418c07f56367e2887f657825e4c28551cc6b55506fc673d156b7fd0ceed17ef` |
| db2_xy | `dcd57a7cae0ff75a3c9f5d91c0d0ca81560e63d705ff52735404c64cf2a50325` |
| db3_desc | `412c398b7c558794d403f2ffe860b050a6c1263be88152073f4353a1f9a1c857` |
| db3_xy | `a2a8b103c2ec13733a75c38ec8ce16d96fbfb6b21a35a73b9e70204599163a39` |
| db4_desc | `797a119d22cd7d28f1aac51395d0b59235dc1e17d118b1fce8994946a72b433a` |
| db4_xy | `eca086bec6b110f7e6da142e889f0e5e8d571c617f0d9c3ca1aa83aef5125530` |
| db5_desc | `322908b2c9a892b3245680f40b2c4a2ef78d6d76cf8d3acffa341be098374cec` |
| db5_xy | `26b011d6e3777d5ac88f5a482fccec636dc081ae07523672f5a177632c619bff` |
| db6_desc | `8dea25a604db152611b4c1146fb95b59c04fb2bfd574ef0694fd369b20eb21fa` |
| db6_xy | `ea5ff2c47312ab5693395e46ed7c72b1f4fb149a2208f8bfb56e8bea399c2b05` |
| foreign | `da2c5a787a64b666ab8aacd68cd9830c259ed2b92ac0a60a5902450a1bf17f26` |
| foreign_desc | `1c6455c2a1cb88079ee873ec75ea2f44135b7aabea64573392cb20fdaf4fd74f` |
| foreign_xy | `16096c6f5f552bc0dc1005e874504be0fa5c6b60e8c84d12c633ad2954dedc7a` |
| frames | `4d58c77a5fe8a12d70740235ee256fd2b26b036ded5a19853249977fc07d74d8` |
| permutation | `0f7330028917aa93819ab44ef2e3717261c5e3f421c75670064ccb526faa0126` |
| query | `5ace99136526285eef133ffd0fd5a22bd77cc838fc711d4b933d2d2e43fbfd3f` |
| query_H | `df1dcea9b72d6fd7fba408acf36b0082d9d5e04955fba18a7b54d943927369a1` |
| query_desc | `af7453c42f90cf7e5548d99290ef781b06d975969b913f6e9f4157871916ec02` |
| query_xy | `de3f58208b2e32dc777ae843c625e280db8c5a53102933c9755f28948487fe53` |
| train_desc | `9fd5205f6ea9e5154f2352ed24490c14cf208cbdc3c760a186529466e022dc79` |
| train_images | `b6120aff52e892bb4b09970b9b8708f5aeae80f6defb91c36fd2aad005784b31` |
| visible | `41ccfb73301a888872bd1a7846323ef9c75ee029580f0d32317536ab28864241` |
