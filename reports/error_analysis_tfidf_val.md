# Error analysis: tfidf_logreg / val (SYNTHETIC data)

Total errors: 18

| lang | true | pred | conf | text |
|---|---|---|---|---|
| ar | complaint | legal_question | 0.3015 | الإدارة رفضت طلبي دون تعليل وأريد التظلم. |
| darja | complaint | legal_question | 0.3914 | الإدارة رفضت طلبي بلا سبب ونحب نتظلم. |
| arabizi | complaint | legal_question | 0.3227 | el idara rfadet talabi bla sabab w n7eb netdhallam. |
| ar | document_request | small_talk | 0.23 | حرر لي رسالة إعذار إلى مقاول متأخر. |
| darja | document_request | complaint | 0.417 | كتبلي رسالة إعذار لمقاول تأخر في الخدمة. |
| arabizi | document_request | complaint | 0.2541 | uktebli resala i3dhar l moqawil ta2khar fel khedma. |
| fr | document_request | procedure_info | 0.2661 | Rédigez une mise en demeure pour un entrepreneur en retard. |
| en | document_request | legal_question | 0.3231 | Write a formal notice letter to a contractor who is behind schedule. |
| ar | legal_question | procedure_info | 0.2527 | ما عقوبة إصدار شيك بدون رصيد؟ |
| arabizi | legal_question | procedure_info | 0.3953 | chno hiya el 3o9oba ta3 chek bla rassid? |
| fr | legal_question | out_of_scope | 0.3062 | Quelle est la sanction pour un chèque sans provision ? |
| en | legal_question | out_of_scope | 0.2864 | What is the penalty for issuing a bounced cheque? |
| fr | out_of_scope | legal_question | 0.3429 | Quel temps fera-t-il demain ? |
| ar | procedure_info | complaint | 0.3033 | كيف أرفع دعوى أمام المحكمة الإدارية؟ |
| darja | procedure_info | out_of_scope | 0.2402 | كيفاش نرفد دعوى قدام المحكمة الإدارية؟ |
| arabizi | procedure_info | out_of_scope | 0.2336 | kifach nerfed da3wa 9odam el mahkama el idariya? |
| fr | procedure_info | legal_question | 0.2362 | Comment déposer un recours devant le tribunal administratif ? |
| arabizi | small_talk | legal_question | 0.4324 | salam, wach rak lyoum? |
