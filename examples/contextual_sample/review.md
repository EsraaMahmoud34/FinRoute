# FinRoute contextual retrieval: live review sample

4 real documents, 8 chunks, Arabic and English. Model: `gemini-3.5-flash-lite`.

Final-sample generation: 31,482 input tokens, 812 output tokens; estimated $0.0114746; 16.25 seconds.

All prompt-validation generations: 24 requests; estimated $0.0338851. Contexts are generated once per prompt revision and reused across downstream embedding models.

24 automated tests passed. Resume: 8 persistent hits, zero network/generation calls, byte-identical reviewed output. Full-dataset contextualization has not started.

Provider cache-read tokens observed: 0. The first key hit explicit-cache quota limits; the second key authenticates, but its cache-creation response was lost and the request was not retried. No provider cache savings are claimed. See second_key_check.json for the possible cache-storage upper bound.

Source review: letter and board-decision dates are distinguished, regulatory terms come from the source, and two language-only defects were corrected with explicit provenance. Original model responses remain unchanged in the checkpoint; edits are listed in context_review_edits.json. Original source chunks, IDs, and metadata are untouched.

An unescaped quotation mark in the fourth regulation input was backed up and escaped without changing its source character. All 31 selected-category inputs now parse (input audit only, no full-dataset generation).

## 1. Circulars/Circular_dated_1_September_2025_regarding_Points_of_Presence_Regulations_for_Banking_Services.json

Chunk ID: `Circular_dated_1_September_2025_regarding_Points_of_Presence_Regulations_for_Banking_Services:00000000-00001398:5ec6060025e2`

Language: `ar`; pages: [1]; scope: `full_document`.

**Original chunk (verbatim)**

```text
القاهرة في : 1 سبتمبر 2025

السيد الأستاذ / رئيس مجلس الإدارة

بنك

تحية طيبة وبعد،

في إطار توجه البنك المركزي نحو إتاحة الخدمات المصرفية لكافة شرائح المجتمع من الأفراد والشركات المتوسطة والصغيرة ومتناهية الصغر بشكل ميسر وبجودة عالية بهدف تعزيز الشمول المالي، وبالأخص بالمناطق النائية والأماكن التي لا يتوافر بها فروع للبنوك، فقد وافق مجلس إدارة البنك المركزي المصري بجلسته المنعقدة في 27 أغسطس 2025 على القرار التالي :

يُ سمح للبنوك بفتح وحدات تواجد الخدمات المصرفية خارج نطاق فروعها، وتُ ستثنى تلك الوحدات من متطلبات التخصيص من رأس مال البنك الأساسي الخاص بفتح الفروع، وذلك وفقاً للمحددات التالية :

1 . أنواع وحدات تواجد الخدمات المصرفية :

<table><tbody><tr><th dir="rtl">التعريف</th><th dir="rtl">بها المسموح الخدمات</th></tr><tr><td dir="rtl">الوحدات المتنقلة (Mobile branches) وحدة تواجد خدمات مصرفية متنقلة غير مرتبطة بموقع ثابت، وقد تتخذ أحد الأشكال التالية ) أتوبيس مجهز، سيارة مجهزة، وحدات مجهزة . . . الخ ( الوحدات الثابتة (Community branches) وحدة تواجد خدمات مصرفية ثابتة ذات بنية تحتية غير مكلفة، وقد تتخذ تلك الوحدات أحد الاشكال التالية على سبيل المثال لا الحصر :</td><td dir="rtl">. السياق هذا في البنك عده يُ لما وفقاً الرقمية المالية والخدمات المصرفية بالخدمات والتوعية المالي التثقيف برامج تقديم . 4 . المصرفية البطاقات تسليم . 3 . الشكاوى استقبال خدمة عن فضلاً إجراءاتها، لاستكمال بالبنك المختصة للإدارات وارسالها ( الخ . . . . . الرقمية المالية الخدمات التحويلات، المصرفية، 
```

**Generated context**

تتضمن هذه القطعة بداية خطاب صادر في 1 سبتمبر 2025 موجه إلى رئيس مجلس إدارة البنك، متضمناً قرار مجلس إدارة البنك المركزي المصري بجلسته المنعقدة في 27 أغسطس 2025 بشأن السماح للبنوك بفتح وحدات تواجد الخدمات المصرفية خارج نطاق فروعها لتعزيز الشمول المالي، مع تحديد أنواع وحدات تواجد الخدمات المصرفية (مثل الوحدات المتنقلة والوحدات الثابتة) والخدمات المصرفية المسموح بها وفقاً لمحددات البنك المركزي.

## 2. Circulars/Circular_dated_1_September_2025_regarding_Points_of_Presence_Regulations_for_Banking_Services.json

Chunk ID: `Circular_dated_1_September_2025_regarding_Points_of_Presence_Regulations_for_Banking_Services:00001198-00002596:e64eb8f7e1d6`

Language: `ar`; pages: [1, 2]; scope: `full_document`.

**Original chunk (verbatim)**

```text
التثقيف برامج تقديم . 4 . المصرفية البطاقات تسليم . 3 . الشكاوى استقبال خدمة عن فضلاً إجراءاتها، لاستكمال بالبنك المختصة للإدارات وارسالها ( الخ . . . . . الرقمية المالية الخدمات التحويلات، المصرفية، البطاقات صإدار القروض، منح العملاء، بيانات تحديث الحسابات، فتح ) المختلفة المصرفية بالمعاملات الخاصة الطلبات تلقي . 2 . فقط الآلي الصراف ماكينات خلال من وإيداع سحب من النقدية العمليات . 1 : يلي لما وفقاً والمتوسطة والصغيرة الصغر متناهية والمشروعات للأفراد المصرفية الخدمات جميع تقديم</td></tr></tbody></table>

5 . اتاحة المشورة المالية لرواد الأعمال وأصحاب المشروعات متناهية الصغر والصغيرة والمتوسطة .

6 . أعمال التسويق والترويج لمنتجات وخدمات البنك .

تقديم خدمات مصرفية محددة للأفراد والمشروعات متناهية الصغر والصغيرة والمتوسطة وفقاً لما يلي :

1 . تلقي الطلبات الخاصة بفتح الحسابات، تحديث بيانات العملاء، إصدار البطاقات المصرفية، الخدمات المالية الرقمية .

2 . تقديم برامج التثقيف المالي والتوعية بالخدمات المصرفية والخدمات المالية الرقمية وفقاً لما يُ عده البنك في هذا السياق .

3 . اتاحة المشورة المالية لرواد الأعمال وأصحاب المشروعات متناهية الصغر والصغيرة والمتوسطة .

4 . أعمال التسويق والترويج لمنتجات وخدمات البنك .

1 . منافذ صغيرة ثابتة بحيث لا تزيد مساحتها عن 100 متر .

2 . وحدات داخل الوحدات المحلية، أو بمراكز الشباب أو بالجمعيات الزراعية أو بداخل مراكز البيع، ... الخ .

الوحدات المؤقتة

(Community pop-ups) وحدة تواجد مؤقتة يقدم فيها ممثلي البنوك خدمات التثقيف المالي والخدمات


```

**Generated context**

يحتوي هذا الجزء من منشور صادر عن البنك المركزي المصري بتاريخ 1 سبتمبر 2025 على أنواع وحدات تواجد الخدمات المصرفية المسموح للبنوك بفتحها خارج نطاق فروعها (مثل الوحدات المتنقلة والثابتة والمؤقتة) والخدمات المصرفية والمشورة المالية وبرامج التثقيف المالي المخصصة للأفراد والمشروعات متناهية الصغر والصغيرة والمتوسطة ضمن محددات تعزيز الشمول المالي.

## 3. Monetary Policy Committee/json/jsons/Arabic/بيان صحفي لجنة السياسة النقدية 9 يوليو 2026.json

Chunk ID: `36865abc8d4416481e3e:00000000-00001396:5f86e668362a`

Language: `ar`; pages: [1]; scope: `full_document`.

**Original chunk (verbatim)**

```text
{"description": "شعار البنك المركزي المصري", "kind": "image", "visible_text": ["البنك المركزي المصري", "CENTRAL BANK OF EGYPT"]}

بيان صحفي — ٩ يوليو ٢٠٢٦

لجنة السياسة النقدية تقرر الإبقاء على أسعار العائد الأساسية دون تغيير

القاهرة، مصر — قررت لجنة السياسة النقدية للبنك المركزي المصري في اجتماعها يوم الخميس الموافق ٩ يوليو ٢٠٢٦ الإبقاء على أسعار العائد الأساسية دون تغيير. وعليه، تقرر تثبيت سعري عائد الإيداع والإقراض لليلة واحدة وسعر العملية الرئيسية للبنك المركزي عند ١٩,٠٠٪ و٢٠,٠٠٪ و١٩,٥٠٪، على الترتيب. كما تم الإبقاء على سعر الائتمان والخصم عند ١٩,٥٠٪. ويأتي هذا القرار انعكاسا لتقييم اللجنة لآخر تطورات التضخم وتوقعاته منذ اجتماعها السابق.

على الصعيد العالمي، واصل النشاط الاقتصادي نموه بوتيرة أبطأ، مقيدا بالتوترات الجيوسياسية، واستمرار حالة عدم اليقين بشأن السياسات التجارية، وضعف الطلب العالمي. ورغم تراجع معدلات التضخم في العديد من الاقتصادات، فلا تزال الضغوط التضخمية قائمة، وإن تفاوتت حدتها، مما دفع البنوك المركزية إلى مواصلة اتباع سياسات نقدية حذرة اتساقا مع الأوضاع الاقتصادية لكل دولة. وفيما يخص أسواق السلع الأساسية، شهدت أسعار الطاقة زيادة في الآونة الأخيرة وسط تصاعد حالة عدم اليقين، بعد أن كانت قد تراجعت جزئيا من ارتفاعاتها الأخيرة عقب اندلاع الصراع. وفي الوقت نفسه، شهدت أسعار السلع الزراعية أنماطا متباينة، مما يعكس تفاوت ظروف العرض والطلب عبر مختلف الأسواق. وعليه، تظل الآفاق العالمية عُرضة لتصاعد حدة المخاطر، لا سيما تفاقم الصراع الإقليمي، وتشديد الأوضاع المالية، 
```

**Generated context**

هذا المقطع مستهل بيان صحفي صادر عن البنك المركزي المصري (لجنة السياسة النقدية) بتاريخ ٩ يوليو ٢٠٢٦، والذي يتناول قرار الإبقاء على أسعار العائد الأساسية دون تغيير (سعر عائد الإيداع والإقراض لليلة واحدة وسعر العملية الرئيسية وسعر الائتمان والخصم)، بالإضافة إلى استعراض التطورات الاقتصادية العالمية وتأثيرها على النشاط الاقتصادي والتضخم وأسواق السلع الأساسية.

## 4. Monetary Policy Committee/json/jsons/Arabic/بيان صحفي لجنة السياسة النقدية 9 يوليو 2026.json

Chunk ID: `36865abc8d4416481e3e:00001194-00002514:c80e382b01eb`

Language: `ar`; pages: [1]; scope: `full_document`.

**Original chunk (verbatim)**

```text
شهدت أسعار السلع الزراعية أنماطا متباينة، مما يعكس تفاوت ظروف العرض والطلب عبر مختلف الأسواق. وعليه، تظل الآفاق العالمية عُرضة لتصاعد حدة المخاطر، لا سيما تفاقم الصراع الإقليمي، وتشديد الأوضاع المالية، واضطرابات سلاسل الإمداد.

وفيما يتعلق بالأوضاع المحلية، تشير تقديرات البنك المركزي الأولية للربع الثاني من عام ٢٠٢٦ إلى تباطؤ طفيف في معدل نمو الناتج المحلي الإجمالي الحقيقي انعكاسا للتأثير السلبي للصراع الإقليمي على النشاط الاقتصادي، وذلك بعد أن شهد النمو تراجعا محدودا إلى ٥,٠٪ في الربع الأول من عام ٢٠٢٦. وبناء عليه، من المتوقع أن تبلغ تقديرات البنك المركزي المصري لنمو الناتج المحلي الإجمالي الحقيقي نحو ٥,٠٪ في المتوسط للسنة المالية ٢٠٢٦/٢٠٢٥، مع استمرار الناتج دون طاقته القصوى، وإن كان من المتوقع أن يقترب تدريجيا من هذا المستوى بحلول النصف الأول من عام ٢٠٢٧. وبالتالي، يشير المسار الحالي لفجوة الناتج إلى أن الضغوط التضخمية من جانب الطلب سوف تظل محدودة على المدى القصير.

وفيما يتعلق بتطورات التضخم، تراجع المعدل السنوي للتضخم العام في يونيو ٢٠٢٦ إلى ١٤,٣٪، مع انخفاض معدله الشهري بشكل ملحوظ مسجلا سالب ٠,٤٪. وفيما يتعلق بالمعدل السنوي للتضخم الأساسي، فقد شهد زيادة طفيفة إلى ١٤,٣٪، انعكاسا للأثر غير المواتي لفترة الأساس، وذلك رغم تباطؤ تطوراته الشهرية إلى ٠,٣٪ مقارنة بالشهر السابق. وجاءت التطورات في كل من التضخم العام والأساسي أقل من أنماطهما المعتادة، مما يعكس التلاشي التدريجي للصدمات الموسمية السابقة.


```

**Generated context (source-reviewed language edit)**

يستعرض البيان الصحفي الصادر عن البنك المركزي المصري في 9 يوليو 2026 آفاق الاقتصاد العالمي وتطورات الأوضاع المحلية (بما في ذلك نمو الناتج المحلي الإجمالي الحقيقي للسنة المالية 2026/2025 ومعدلات التضخم العام والأساسي في يونيو 2026) الصادر عن لجنة السياسة النقدية.

## 5. Monetary Policy Committee/json/jsons/English/MPC Press Release - 9 July 2026.json

Chunk ID: `c3967d7d8f9a1653cb11:00000000-00000701:faf82ad0ed88`

Language: `en`; pages: [1]; scope: `full_document`.

**Original chunk (verbatim)**

```text
{"description": "Central Bank of Egypt logo", "kind": "image", "visible_text": ["البنك المركزي المصري", "CENTRAL BANK OF EGYPT"]}

Press Release — July 9, 2026

MPC decides to keep key policy rates unchanged

Cairo, Egypt — The Monetary Policy Committee (MPC) of the Central Bank of Egypt (CBE) has decided to keep its key policy rates unchanged. The overnight deposit rate, overnight lending rate, and the rate of the main operation remain at 19.00 percent, 20.00 percent, and 19.50 percent, respectively. The discount rate was also maintained at 19.50 percent. This decision reflects the Committee’s assessment of current inflation dynamics and the evolving outlook since the previous MPC meeting.


```

**Generated context**

This chunk from the Central Bank of Egypt (CBE) press release dated July 9, 2026, details the Monetary Policy Committee's (MPC) decision to keep key policy rates unchanged, specifying the overnight deposit rate (19.00%), overnight lending rate (20.00%), main operation rate (19.50%), and discount rate (19.50%).

## 6. Monetary Policy Committee/json/jsons/English/MPC Press Release - 9 July 2026.json

Chunk ID: `c3967d7d8f9a1653cb11:00000493-00001573:06b2025cf857`

Language: `en`; pages: [1]; scope: `full_document`.

**Original chunk (verbatim)**

```text
respectively. The discount rate was also maintained at 19.50 percent. This decision reflects the Committee’s assessment of current inflation dynamics and the evolving outlook since the previous MPC meeting.

Globally, economic activity continues to grow at a slower pace, constrained by geopolitical volatility, persistent trade policy uncertainty, and subdued demand conditions. While disinflation has broadly continued across many economies, inflationary pressures remain—though unevenly distributed—prompting central banks to maintain a cautious monetary policy stance in line with respective economic conditions. Within commodity markets, energy prices recently increased amid heightened uncertainty, following a decline from their conflict-triggered peaks. Meanwhile, agricultural commodity prices have exhibited divergent movements, reflecting heterogeneous supply and demand conditions across markets. Overall, the global outlook remains vulnerable to escalating risks, particularly resurgent regional conflict, tighter financial conditions, and supply chain disruptions.


```

**Generated context**

This Central Bank of Egypt Press Release dated July 9, 2026, details the Monetary Policy Committee (MPC) decision to keep key policy rates unchanged and discusses global economic conditions, including geopolitical volatility, commodity markets, and disinflation trends across economies.

## 7. Regulations Book/cbe_bank_licensing_ch1_1.json

Chunk ID: `cbe_bank_licensing_ch1:00000000-00001256:113d8c599446`

Language: `ar`; pages: [1]; scope: `full_document`.

**Original chunk (verbatim)**

```text
الفصل الأول: قواعد ترخيص وتسجيل بنك أو فرع بنك أجنبي

١- شروط الترخيص :

1- أن يتخذ مقدم الطلب أحد الأشكال القانونية الآتية:

۱-۱- شركة مساهمة مصرية جميع أسهمها أسمية، وألا يقل رأس المال المصدر والمدفوع بالكامل عن خمسة مليارات جنيه مصري أو ما يعادلها بالعملات الحرة.

۲-۱-۱ فرع بنك أجنبي يتمتع مركزه الرئيسي بجنسية محددة ويخضع لرقابة سلطة رقابية في الدولة التي يقع فيها مركزه الرئيسي، وألا يقل رأس المال المخصص لنشاط فرع البنك الأجنبي في جمهورية مصر العربية عن مائة وخمسين مليون دولار أمريكي أو ما يعادلها بالعملات الحرة.

١-٢ وضوح هيكل الملكية - شاملاً الأطراف المرتبطة - بما يكفل التعرف على المستفيد النهائي والتأكد من مشروعيه مصدر الأموال.

١- ألا يكون الترخيص متعارضاً مع المصلحة الاقتصادية العامة للدولة.

١-٤ ألا يؤدي الترخيص إلى الإخلال بقواعد المنافسة ومنع الممارسات الاحتكارية.

١-٥ ألا يكون الاسم التجاري الذي يتخذه البنك مماثلا أو مشابها على نحو يثير اللبس مع اسم بنك آخر أو منشأة أخرى.

١-٦ كفاءة دراسة الجدوى المالية والاقتصادية والمتضمنة بيان الهدف من تأسيسه، وخطة عمله، وطبيعة الأنشطة والخدمات التي سيؤديها، ودراسة للسوق توضح قدرته على تعبئة المدخرات وتوظيفها.

١-٧ أن يتوافر في ذوي الشأن ( مثل المؤسسين، المستفيدين النهائيين من الأشخاص الاعتبارية من المؤسسين، أعضاء مجلس الإدارة، المسئولين الرئيسين النزاهة، وحسن السمعة، والملاءة المالية.


```

**Generated context**

البنك المركزي المصري، وثيقة "الفصل الأول: قواعد ترخيص وتسجيل بنك أو فرع بنك أجنبي"، الصادرة بتاريخ 14 نوفمبر 2021، وتتناول شروط ترخيص بنك أو فرع بنك أجنبي، وتتضمن الأشكال القانونية المطلوبة مثل شركات المساهمة المصرية برأس مال لا يقل عن خمسة مليارات جنيه أو فروع البنوك الأجنبية برأس مال مخصص لا يقل عن مائة وخمسين مليون دولار، وشروط هيكل الملكية، وعدم التعارض مع المصلحة الاقتصادية والمنافسة، ووضوح دراسة الجدوى والنزاهة وحسن السمعة لذوي الشأن.

## 8. Regulations Book/cbe_bank_licensing_ch1_1.json

Chunk ID: `cbe_bank_licensing_ch1:00001051-00002371:e77409f1c749`

Language: `ar`; pages: [1, 2]; scope: `full_document`.

**Original chunk (verbatim)**

```text
تعبئة المدخرات وتوظيفها.

١-٧ أن يتوافر في ذوي الشأن ( مثل المؤسسين، المستفيدين النهائيين من الأشخاص الاعتبارية من المؤسسين، أعضاء مجلس الإدارة، المسئولين الرئيسين النزاهة، وحسن السمعة، والملاءة المالية.

1- في حالة حصول البنك الأجنبي أو المؤسسة المالية الأجنبية على تصنيف ائتماني من قبل إحدى وكالات التصنيف الائتمانية العالمية & ,Fitch Ratings, Moody's يتم تقديم ما يفيد ذلك.

وبالإضافة إلى ما تقدم، يُشترط ما يلي بالنسبة لفرع البنك الأجنبي أو الشركة المساهمة المصرية التابعة لبنك أجنبي أو لمؤسسة مالية أجنبية:

• أن يتمتع المركز الرئيسي بجنسية محددة.

کتاب نائب محافظ البنك المركزي المصري بتاريخ ١٤ نوفمبر ۲۰۲۱

۱

• أن يكون لدى المركز الرئيسي سياسات لمكافحة الفساد والرشوة ومكافحة غسل الأموال وتمويل الارهاب.

• أن يخضع المركز الرئيسي لرقابة السلطة الرقابية المناظرة في الدولة التي يقع فيها، ويحصل على موافقة تلك السلطة على العمل في جمهورية مصر العربية.

• أن تطبق السلطة الرقابية المناظرة مبدأ الرقابة المجمعة، وأن تبدي عدم ممانعة في تطبيق مبدأ الرقابة المشتركة مع البنك المركزي.

- إجراءات الحصول على الموافقة المبدئية:

۱-۲ تقديم طلب إلى البنك المركزي للحصول على الموافقة المبدئية لاتخاذ إجراءات تأسيس بنك أو فرع البنك الأجنبي مرفقاً به المستندات المشار إليها بالبند (۳) أدناه، وما يفيد سداد رسم فحص الطلب البالغ مليون جنيه للبنك المتخذ شكل شركة مساهمة مصرية أو خمسين ألف دولار أمريكي بالنسبة لفرع البنك الأجنبي.


```

**Generated context (source-reviewed language edit)**

يتناول هذا الجزء من "الفصل الأول: قواعد ترخيص وتسجيل بنك أو فرع بنك أجنبي" الصادر عن البنك المركزي المصري شروط الترخيص لذوي الشأن والمراكز الرئيسية للبنوك الأجنبية، بالإضافة إلى إجراءات الحصول على الموافقة المبدئية وسداد رسوم فحص الطلب.
