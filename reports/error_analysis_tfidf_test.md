# Error analysis: tfidf_logreg / test (SYNTHETIC data)

Total errors: 19

| lang | true | pred | conf | text |
|---|---|---|---|---|
| ar | complaint | small_talk | 0.2604 | تعرضت للاحتيال من طرف بائع عبر الإنترنت. |
| darja | complaint | small_talk | 0.243 | تعرضت للنصب من بائع على الأنترنت. |
| arabizi | complaint | document_request | 0.2283 | t3arradt lennasb men bayi3 3la lenternet. |
| en | document_request | complaint | 0.3335 | I want the application form for registering a trademark. |
| ar | legal_question | out_of_scope | 0.4114 | من هو الوريث الشرعي حسب قانون الأسرة؟ |
| darja | legal_question | small_talk | 0.2676 | شكون يورث حسب قانون العائلة؟ |
| en | legal_question | procedure_info | 0.2616 | Who are the legal heirs under the family code? |
| ar | out_of_scope | legal_question | 0.3222 | اقترح علي فيلما جيدا لهذا المساء. |
| darja | out_of_scope | small_talk | 0.4429 | قترحلي فيلم مليح لهذا العشية. |
| arabizi | out_of_scope | small_talk | 0.2779 | 9tarahli film mli7 lhad el 3chiya. |
| fr | out_of_scope | procedure_info | 0.2944 | Suggère-moi un bon film pour ce soir. |
| en | out_of_scope | document_request | 0.3154 | Suggest a good movie for tonight. |
| darja | procedure_info | legal_question | 0.2498 | قداه يدوم تسجيل الملكية العقارية؟ |
| arabizi | procedure_info | legal_question | 0.4193 | 9adach yedoum tasjil el milkiya el 3a9ariya? |
| fr | procedure_info | document_request | 0.3428 | Combien de temps dure l'enregistrement d'un titre foncier ? |
| ar | small_talk | legal_question | 0.3002 | شكرا جزيلا على مساعدتك. |
| darja | small_talk | legal_question | 0.3143 | بصح شكرا على المساعدة. |
| arabizi | small_talk | legal_question | 0.3303 | saha barka 3la el mousa3ada. |
| fr | small_talk | procedure_info | 0.3322 | Merci beaucoup pour votre aide. |
