"""Build the SYNTHETIC starter intent dataset (data/synthetic/intents_starter.jsonl) + splits.

All examples are hand-written, generic, and flagged synthetic=True. They contain no real legislation
and no personal data. Each family is one request expressed in 5 language varieties; the whole family
shares a doc_group so it is never split across train/val/test (prevents cross-lingual leakage).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalai.data.jsonl import group_split, validate_intent_dataset, write_jsonl  # noqa: E402
from legalai.schemas import Intent, IntentExample, Language  # noqa: E402

L = Language
# (intent, ar, darja, arabizi, fr, en)
FAMILIES: list[tuple[str, str, str, str, str, str]] = [
    # ---- legal_question ----
    ("legal_question", "ما هي مدة التقادم في الدعاوى المدنية؟", "واش هي مدة التقادم في القضايا المدنية؟",
     "wach hiya moudet ettakadom fel 9adaya el madaniya?", "Quel est le délai de prescription pour une action civile ?",
     "What is the limitation period for a civil lawsuit?"),
    ("legal_question", "هل يحق للمؤجر طرد المستأجر دون إنذار؟", "واش يقدر صاحب الدار يخرج الكرايو بلا ما يعلمو؟",
     "wach yeqder sahib eddar ykhrej el kirayo bla ma y3alemou?", "Le bailleur peut-il expulser le locataire sans préavis ?",
     "Can a landlord evict a tenant without notice?"),
    ("legal_question", "ما هي حقوق العامل عند الفصل التعسفي؟", "شنو هي حقوق الخدام كي يطردوه بلا سبب؟",
     "chno hiya 7okouk el khedam ki yetrdouh bla sabab?", "Quels sont les droits d'un salarié en cas de licenciement abusif ?",
     "What are an employee's rights in case of unfair dismissal?"),
    ("legal_question", "هل العقد الشفوي ملزم قانونا؟", "واش العقد بالهدرة يلزم قانونيا؟",
     "wach el 3a9d bel hadra yelzem qanouniyan?", "Un contrat verbal est-il juridiquement contraignant ?",
     "Is a verbal contract legally binding?"),
    ("legal_question", "من هو الوريث الشرعي حسب قانون الأسرة؟", "شكون يورث حسب قانون العائلة؟",
     "chkoun yewreth 7asab 9anoun el 3a2ila?", "Qui sont les héritiers légaux selon le code de la famille ?",
     "Who are the legal heirs under the family code?"),
    ("legal_question", "ما عقوبة إصدار شيك بدون رصيد؟", "شنو هي العقوبة تاع الشيك بلا رصيد؟",
     "chno hiya el 3o9oba ta3 chek bla rassid?", "Quelle est la sanction pour un chèque sans provision ?",
     "What is the penalty for issuing a bounced cheque?"),
    ("legal_question", "هل يجوز الحجز على الراتب الشهري؟", "واش يقدرو يحجزو على الراتب الشهري؟",
     "wach yeqdrou ye7jezou 3la er-ratib echahri?", "Peut-on saisir le salaire mensuel d'un débiteur ?",
     "Can a monthly salary be garnished by creditors?"),
    # ---- document_request ----
    ("document_request", "أريد نموذج عقد إيجار سكني.", "نحب نموذج تاع عقد كراء.",
     "n7eb modèle ta3 3a9d kiraa.", "Je voudrais un modèle de contrat de bail d'habitation.",
     "I need a template for a residential lease agreement."),
    ("document_request", "اكتب لي طلبا لاستخراج شهادة الميلاد.", "ديرلي طلب باش نخرج شهادة الميلاد.",
     "dirli talab bach nkhrej chahadat el milad.", "Rédigez-moi une demande d'extrait d'acte de naissance.",
     "Draft me a request for a birth certificate."),
    ("document_request", "أحتاج صيغة وكالة عامة.", "نحتاج صيغة تاع وكالة عامة.",
     "na7tej siyagha ta3 wakala 3ama.", "J'ai besoin d'un modèle de procuration générale.",
     "I need a general power of attorney template."),
    ("document_request", "حرر لي رسالة إعذار إلى مقاول متأخر.", "كتبلي رسالة إعذار لمقاول تأخر في الخدمة.",
     "uktebli resala i3dhar l moqawil ta2khar fel khedma.", "Rédigez une mise en demeure pour un entrepreneur en retard.",
     "Write a formal notice letter to a contractor who is behind schedule."),
    ("document_request", "هل يمكنك إعداد عقد عمل محدد المدة؟", "تقدر دير عقد خدمة محدد المدة؟",
     "teqder dir 3a9d khedma mouhaddad el moudda?", "Pouvez-vous préparer un contrat de travail à durée déterminée ?",
     "Can you prepare a fixed-term employment contract?"),
    ("document_request", "أريد استمارة طلب تسجيل علامة تجارية.", "نحب الاستمارة تاع تسجيل علامة تجارية.",
     "n7eb el istimara ta3 tasjil 3alama tijariya.", "Je souhaite le formulaire de dépôt de marque commerciale.",
     "I want the application form for registering a trademark."),
    ("document_request", "زودني بنموذج تنازل عن حق.", "عطيني نموذج تاع تنازل على حق.",
     "3tini namouzaj ta3 tanazol 3la 7a99.", "Donnez-moi un modèle d'acte de renonciation à un droit.",
     "Give me a template for a waiver of rights."),
    # ---- procedure_info ----
    ("procedure_info", "ما هي خطوات تسجيل شركة ذات مسؤولية محدودة؟", "كيفاش نسجل شركة ذات مسؤولية محدودة؟",
     "kifach nsajel charika dhat mas2ouliya mahdouda?", "Quelles sont les étapes pour créer une SARL ?",
     "What are the steps to register a limited liability company?"),
    ("procedure_info", "كيف أرفع دعوى أمام المحكمة الإدارية؟", "كيفاش نرفد دعوى قدام المحكمة الإدارية؟",
     "kifach nerfed da3wa 9odam el mahkama el idariya?", "Comment déposer un recours devant le tribunal administratif ?",
     "How do I file a case before the administrative court?"),
    ("procedure_info", "ما هي الوثائق المطلوبة لاستخراج جواز السفر؟", "شنو هي الوراق لي نحتاجهم باش نخرج جواز السفر؟",
     "chno hiya el wra9 li na7tajhoum bach nkhrej passeport?", "Quels documents faut-il pour obtenir un passeport ?",
     "Which documents are required to get a passport?"),
    ("procedure_info", "كيف أطلب الطلاق بالتراضي؟", "كيفاش نطلب الطلاق بالتراضي؟",
     "kifach net lab et-talaq bettaradi?", "Comment demander un divorce par consentement mutuel ?",
     "How do I request a divorce by mutual consent?"),
    ("procedure_info", "ما هي إجراءات الطعن في حكم ابتدائي؟", "شنو هي الإجراءات باش نطعن في حكم ابتدائي؟",
     "chno hiya el ijra2at bach nat3an fi 7okm ibtida2i?", "Quelle est la procédure pour faire appel d'un jugement de première instance ?",
     "What is the procedure to appeal a first-instance judgment?"),
    ("procedure_info", "أين أقوم بتصديق عقد بيع عقار؟", "وين نصدق عقد بيع تاع دار؟",
     "win nsaddeq 3a9d bay3 ta3 dar?", "Où faire authentifier un acte de vente immobilière ?",
     "Where do I get a property sale deed notarized?"),
    ("procedure_info", "كم يستغرق تسجيل الملكية العقارية؟", "قداه يدوم تسجيل الملكية العقارية؟",
     "9adach yedoum tasjil el milkiya el 3a9ariya?", "Combien de temps dure l'enregistrement d'un titre foncier ?",
     "How long does property title registration take?"),
    # ---- complaint ----
    ("complaint", "أريد تقديم شكوى ضد جاري بسبب الضوضاء.", "نحب نشكي بجاري بسبب الصداع والضوضاء.",
     "n7eb nechki b jari bsabab eddaw9a.", "Je veux porter plainte contre mon voisin pour nuisances sonores.",
     "I want to file a complaint against my neighbor for noise."),
    ("complaint", "تم احتجاز مبلغ ضماني ولم يُرجع إلي.", "حبسولي الضمان تاعي وما رجعوهش.",
     "7absouli eddamane ta3i w ma rajj3ouhch.", "On a retenu ma caution et elle ne m'a pas été restituée, je me plains.",
     "My deposit was withheld and never returned, and I want to complain."),
    ("complaint", "الإدارة رفضت طلبي دون تعليل وأريد التظلم.", "الإدارة رفضت طلبي بلا سبب ونحب نتظلم.",
     "el idara rfadet talabi bla sabab w n7eb netdhallam.", "L'administration a refusé ma demande sans motif et je veux contester.",
     "The administration refused my request without reason and I want to appeal."),
    ("complaint", "صاحب العمل لم يدفع أجري منذ ثلاثة أشهر.", "صاحب الخدمة ما خلصنيش من 3 شهور.",
     "sa7ib el khedma ma khallesnich men 3 chhour.", "Mon employeur ne m'a pas payé depuis trois mois, je veux déposer plainte.",
     "My employer hasn't paid me for three months and I want to report it."),
    ("complaint", "تعرضت للاحتيال من طرف بائع عبر الإنترنت.", "تعرضت للنصب من بائع على الأنترنت.",
     "t3arradt lennasb men bayi3 3la lenternet.", "J'ai été victime d'une arnaque par un vendeur en ligne et je porte plainte.",
     "I was scammed by an online seller and want to file a complaint."),
    ("complaint", "اشتكي من تأخر المحكمة في تحديد جلسة قضيتي.", "نشكي بلي المحكمة تأخرت في تحديد جلسة تاع قضيتي.",
     "nechki bli el mahkama ta2khret fi ta7did jalsa ta3 9adiyti.", "Je me plains du retard du tribunal à fixer l'audience de mon affaire.",
     "I'm complaining about the court's delay in scheduling my hearing."),
    # ---- small_talk ----
    ("small_talk", "مرحبا، كيف حالك اليوم؟", "السلام عليكم، واش راك اليوم؟",
     "salam, wach rak lyoum?", "Bonjour, comment allez-vous aujourd'hui ?", "Hello, how are you today?"),
    ("small_talk", "شكرا جزيلا على مساعدتك.", "بصح شكرا على المساعدة.",
     "saha barka 3la el mousa3ada.", "Merci beaucoup pour votre aide.", "Thank you so much for your help."),
    ("small_talk", "من أنت وماذا تستطيع أن تفعل؟", "شكون نتا وواش تقدر دير؟",
     "chkoun nta w wach teqder dir?", "Qui êtes-vous et que pouvez-vous faire ?", "Who are you and what can you do?"),
    ("small_talk", "صباح الخير، أتمنى لك يوما سعيدا.", "صباح الخير، نتمنالك نهار مليح.",
     "sba7 elkhir, netmenalek nhar mli7.", "Bonne journée à vous !", "Good morning, have a great day!"),
    ("small_talk", "مع السلامة، إلى اللقاء.", "بصحتك، نشوفك مبعد.",
     "bessa7a, nchoufek mba3d.", "Au revoir, à bientôt.", "Goodbye, see you later."),
    ("small_talk", "أنت مفيد جدا اليوم.", "نتا مليح بزاف اليوم.",
     "nta mli7 bezzaf lyoum.", "Vous êtes très utile aujourd'hui.", "You are very helpful today."),
    # ---- out_of_scope ----
    ("out_of_scope", "ما هي وصفة الكسكسي التقليدي؟", "كيفاش نحضر الكسكسي؟",
     "kifach n7adher el keskes?", "Quelle est la recette du couscous traditionnel ?", "What is the recipe for traditional couscous?"),
    ("out_of_scope", "من فاز بكأس إفريقيا الأخيرة؟", "شكون ربح كأس إفريقيا الأخيرة؟",
     "chkoun reb7 coupe d'Afrique el akhira?", "Qui a gagné la dernière Coupe d'Afrique ?", "Who won the last Africa Cup of Nations?"),
    ("out_of_scope", "كيف أتعلم البرمجة بلغة بايثون؟", "كيفاش نتعلم البرمجة بالبايثون؟",
     "kifach net3alem el programmation bel python?", "Comment apprendre la programmation en Python ?", "How do I learn Python programming?"),
    ("out_of_scope", "كيف سيكون الطقس غدا؟", "كيفاش يكون الجو غدوة؟",
     "kifach ykoun eljaw ghodwa?", "Quel temps fera-t-il demain ?", "What will the weather be like tomorrow?"),
    ("out_of_scope", "اقترح علي فيلما جيدا لهذا المساء.", "قترحلي فيلم مليح لهذا العشية.",
     "9tarahli film mli7 lhad el 3chiya.", "Suggère-moi un bon film pour ce soir.", "Suggest a good movie for tonight."),
    ("out_of_scope", "ما هو أفضل هاتف ذكي حاليا؟", "شنو هو احسن تيليفون دوك؟",
     "chno houwa a7sen téléphone douk?", "Quel est le meilleur smartphone actuellement ?", "What is the best smartphone right now?"),
]

LANG_ORDER = [L.ARABIC, L.DARJA, L.ARABIZI, L.FRENCH, L.ENGLISH]


def build() -> list[IntentExample]:
    rows: list[IntentExample] = []
    for fi, fam in enumerate(FAMILIES):
        intent, *texts = fam
        assert len(texts) == 5, f"family {fi} must have 5 variants"
        for lang, text in zip(LANG_ORDER, texts):
            rows.append(IntentExample(
                id=f"syn-{fi:03d}-{lang.value}", text=text, label=Intent(intent), language=lang,
                synthetic=True, doc_group=f"fam-{fi:03d}",
                notes="SYNTHETIC hand-written example; not real user data; not legal content",
            ))
    return rows


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    rows = build()
    stats = validate_intent_dataset(rows)
    out = root / "data" / "synthetic"
    write_jsonl(out / "intents_starter.jsonl", rows)
    tr, va, te = group_split(rows, val=0.15, test=0.2, seed=42)
    write_jsonl(out / "intents_train.jsonl", tr)
    write_jsonl(out / "intents_val.jsonl", va)
    write_jsonl(out / "intents_test.jsonl", te)
    print("stats:", stats)
    print(f"train={len(tr)} val={len(va)} test={len(te)}")
