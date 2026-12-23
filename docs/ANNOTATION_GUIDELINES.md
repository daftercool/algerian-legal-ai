# Annotation Guidelines — Intent Classification (v0.1)

> The starter dataset (`data/synthetic/intents_starter.jsonl`) is **SYNTHETIC**: hand-written
> examples, every row has `synthetic: true`. It contains no real legislation and no real user data.
> It exists to exercise the pipeline, not to support claims about real-world performance.

## Labels

| Label | Definition | Example |
|---|---|---|
| `legal_question` | Asks what the law says / rights / penalties / validity. Seeks legal information. | "Is a verbal contract binding?" |
| `document_request` | Asks to draft or provide a template/form/letter/contract. | "I need a lease template." |
| `procedure_info` | Asks how/where/which documents/how long for an administrative or judicial procedure. | "How do I register a company?" |
| `complaint` | Reports a grievance and wants to complain, report, contest or appeal a treatment. | "My employer hasn't paid me; I want to report it." |
| `small_talk` | Greetings, thanks, farewells, questions about the assistant. | "Hello, how are you?" |
| `out_of_scope` | Anything not legal/administrative (recipes, sport, tech, weather). | "Recipe for couscous?" |

## Decision rules (apply in order)
1. No legal/administrative content and not a social phrase → `out_of_scope`.
2. Purely social (greeting/thanks/bye/about-the-bot) → `small_talk`.
3. Requests an artifact (template, draft, form, letter) → `document_request`, even if the topic is a legal one.
4. Expresses a personal grievance + intent to act against someone/something → `complaint`.
5. "How/where/which documents/how long" for a process → `procedure_info`.
6. Otherwise a question about legal content → `legal_question`.
Mixed intents: label the **primary** request (the one a reply must address first); note it in `notes`.

## Language labels (`language`)
- `ar`: Modern Standard Arabic, Arabic script.
- `darja`: Algerian dialect in Arabic script (markers like واش، كيفاش، نحب، بزاف، ديال/متاع).
- `arabizi`: Arabic/Darja in Latin script with digits (3=ع، 7=ح، 9=ق، 5=خ، 2=ء).
- `fr`, `en`: French / English. Code-switched text takes the language of the matrix clause; note the switch.

## Privacy & safety
- **Never** include real names, ID numbers, phone numbers, addresses, case numbers or user chat logs.
- Replace any such detail with a placeholder (`<NAME>`, `<ID>`); the Gemini module refuses text that looks private.
- Real data must be anonymized and have documented consent before it enters `data/`.

## Splitting
- All paraphrases/translations of one request share one `doc_group`; groups are never split across
  train/val/test (see `legalai.data.jsonl.group_split`, stratified by label, seed 42).

## Quality checks
- Two annotators per real example; report Cohen's kappa. (Not applicable to the synthetic starter set.)
- Review `reports/error_analysis_*.md` after every baseline run for label noise.
