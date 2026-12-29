import type { Language } from '@/lib/i18n';

export type Exchange = {
  answer: string;
  question: string;
  source?: ExchangeSource;
};

export type ExchangeSource = {
  title: string;
  type: string;
};

const MACEDONIAN: readonly Exchange[] = [
  {
    answer:
      'Треба да ги положиш сите задолжителни предмети и да освоиш 180 ЕКТС на тригодишни, односно 240 ЕКТС на четиригодишни студии, заедно со евидентирана студентска пракса. Потребно е и да го запишеш предметот „Дипломска работа“ и да одбраниш одобрена тема.',
    question: 'Кои се условите за дипломирање?',
    source: { title: 'Постапка за дипломирање', type: 'прашање' },
  },
  {
    answer:
      'Да, најдоцна две недели од почетокот на наставата. Барањето се поднесува преку [[е-Документи]] со коментар кој предмет со кој го заменуваш, а надоместот е 1.500 денари. За секој предмет се поднесува посебно барање.',
    question:
      'Дали можам да променам изборен предмет откако сум запишал семестар?',
    source: { title: 'Промена на предмет', type: 'прашање' },
  },
  {
    answer:
      'Нема услов за минимален број претходно освоени кредити. При уписот запишуваш најмалку 21 ЕКТС, најмногу 35 редовно, а до 40 со одобрена молба, и тоа само предмети за кои ги исполнуваш предусловите.',
    question: 'Колку кредити ми требаат за да запишам нареден семестар?',
    source: {
      title: 'Правилник за студии на прв и втор циклус · Член 16',
      type: 'документ',
    },
  },
  {
    answer:
      'Барањето се поднесува преку [[е-Документи]], со уплата од 2.000 денари. Мирувањето е дозволено најмногу една академска година, а додека трае не можеш да запишуваш ниту да полагаш предмети.',
    question: 'Како да поднесам барање за мирување на студиите?',
    source: { title: 'Мирување на студии', type: 'прашање' },
  },
  {
    answer:
      'Непријавен испит можеш дополнително да го пријавиш за која било измината сесија, со „Барање за задоцнето пријавување на испит“ во [[е-Документи]]. Казната е 1.000 денари за секој испит, а по уплатата ја известуваш Студентската служба.',
    question: 'Што се случува ако не пријавам испит во предвидениот рок?',
    source: {
      title: 'Закаснето пријавување испити (со казна)',
      type: 'прашање',
    },
  },
  {
    answer:
      'За семестар со 30 ЕКТС: 8.350 денари во државна и 14.500 во приватна квота за зимски семестар, односно 7.600 и 13.750 за летен. Точната партиципација за твојот упис е прикажана во [[iKnow]].',
    question: 'Колку изнесува трошокот при запишување на семестар?',
    source: {
      title: 'Уплата и трошоци при запишување на семестар',
      type: 'прашање',
    },
  },
  {
    answer:
      'Барањето се поднесува преку [[е-Документи]]. Електронското уверение е бесплатно, а хартиеното чини 100 денари и се подига според известувањето на студентската е-пошта.',
    question: 'Како да добијам уверение за редовен студент?',
    source: { title: 'Потврди и уверенија', type: 'прашање' },
  },
  {
    answer:
      'Студентската служба е во зградата на ТМФ, до лабораторијата 117. Работи секој работен ден од 09:00 до 12:00 часот.',
    question: 'Каде се наоѓа студентската служба и кое е работното време?',
    source: { title: 'Студентска служба', type: 'прашање' },
  },
  {
    answer:
      'Праксата трае по еден месец за секоја студиска година освен првата, вкупно два месеца на тригодишни и три на четиригодишни студии. Се евидентира електронски преку [[порталот за студентски пракси]], каде компанијата ја внесува, а ти водиш дневник.',
    question: 'Како се евидентира студентската пракса и колку трае?',
    source: { title: 'Пракса', type: 'прашање' },
  },
  {
    answer:
      'Преминот не се смета за промена на студиска програма: изборот се прави пред одбраната на дипломската. Треба да ги положиш задолжителните предмети од тригодишната варијанта, да освоиш 180 ЕКТС и да имаш два месеца евидентирана пракса.',
    question:
      'Кои се условите за префрлање од четиригодишни на тригодишни студии?',
    source: {
      title: '3 (три) / 4 (четири) годишни студии',
      type: 'прашање',
    },
  },
  {
    answer:
      'Оперативни системи го држат повеќе професори, меѓу кои Боро Јакимовски, Невена Ацковска, Игор Мишковски, Костадин Мишев и Сашо Граматиков.',
    question: 'Кои професори го држат предметот Оперативни системи?',
  },
  {
    answer:
      'Од базата на дипломски работи: детекција на упади со машинско учење, дијагноза на рана Алцхајмерова болест, предвидување туристички посети во Охрид и персонализирана препорака на фитнес-програми. Повеќе теми има на [[ФИНКИ Хаб / Дипломски трудови]].',
    question:
      'Дај ми примери на дипломски теми од областа на машинското учење.',
  },
  {
    answer:
      'Предлог-наслов: „Развој и евалуација на прогресивна веб-апликација со микросервисна архитектура“. Предлог-комисија: Димитар Трајанов како ментор, со Сашо Граматиков и Ана Тодоровска како членови, врз основа на сродни дипломски трудови.',
    question:
      'Предложи ми наслов и комисија за дипломска од областа на веб-технологии.',
  },
  {
    answer:
      'Има три испитни сесии: јануари и февруари, јуни, и август и септември. Предметот може да го положиш и преку колоквиуми.',
    question: 'Кога се испитните сесии?',
    source: {
      title: 'Испитни сесии',
      type: 'прашање',
    },
  },
  {
    answer:
      'ФИНКИ Хаб е независна студентска иницијатива што прави алатки и ресурси за студентите на ФИНКИ: [[снимки од часови]], [[каталог на предмети]] и [[статистика за дипломски]]. Можеш да се вклучиш преку [[Discord-заедницата]] или со придонес на [[GitHub]].',
    question: 'Што е ФИНКИ Хаб и како да се вклучам во заедницата?',
    source: { title: 'Што е ФИНКИ Хаб', type: 'прашање' },
  },
];

const ENGLISH: readonly Exchange[] = [
  {
    answer:
      "You need to pass all mandatory courses and earn 180 ECTS on three-year or 240 ECTS on four-year studies, with your student internship recorded. You also enroll in the course „Дипломска работа“ (bachelor's thesis) and defend an approved topic.",
    question: 'What are the requirements to graduate?',
    source: { title: 'Постапка за дипломирање', type: 'FAQ' },
  },
  {
    answer:
      'Yes, up to two weeks after classes start. Submit the request in [[е-Документи]] and say which course replaces which. The fee is 1,500 denars, with a separate request for each course.',
    question: 'Can I change an elective after enrolling in the semester?',
    source: { title: 'Промена на предмет', type: 'FAQ' },
  },
  {
    answer:
      'There is no minimum of credits already earned. You enroll in at least 21 ECTS and at most 35, or up to 40 with an approved request, and only in courses whose prerequisites you meet.',
    question: 'How many credits do I need to enroll in the next semester?',
    source: {
      title: 'Правилник за студии на прв и втор циклус · Член 16',
      type: 'document',
    },
  },
  {
    answer:
      'The student office is in the ТМФ building, next to lab 117. It is open every working day from 09:00 to 12:00.',
    question: 'Where is the student office and when is it open?',
    source: { title: 'Студентска служба', type: 'FAQ' },
  },
  {
    answer:
      'Submit the request in [[е-Документи]]. The electronic certificate is free, and the paper one costs 100 denars and is picked up when your student email says so.',
    question: 'How do I get a certificate that I am a regular student?',
    source: { title: 'Потврди и уверенија', type: 'FAQ' },
  },
];

const ALBANIAN: readonly Exchange[] = [
  {
    answer:
      "Duhet t'i kalosh të gjitha lëndët e detyrueshme dhe të fitosh 180 ECTS në studimet trevjeçare, përkatësisht 240 ECTS në ato katërvjeçare, me praktikë studentore të evidentuar. Duhet edhe ta regjistrosh lëndën „Дипломска работа“ (punimi i diplomës) dhe të mbrosh një temë të miratuar.",
    question: 'Cilat janë kushtet për diplomim?',
    source: { title: 'Постапка за дипломирање', type: 'pyetje' },
  },
  {
    answer:
      'Po, më së voni dy javë nga fillimi i mësimit. Kërkesa bëhet përmes [[е-Документи]], me koment se cila lëndë zëvendësohet me cilën. Tarifa është 1.500 denarë dhe për çdo lëndë bëhet kërkesë e veçantë.',
    question:
      'A mund ta ndryshoj një lëndë zgjedhore pasi e kam regjistruar semestrin?',
    source: { title: 'Промена на предмет', type: 'pyetje' },
  },
  {
    answer:
      'Nuk ka kusht për numër minimal të krediteve të fituara. Regjistron së paku 21 ECTS dhe më së shumti 35, ose deri në 40 me kërkesë të miratuar, dhe vetëm lëndë për të cilat i plotëson parakushtet.',
    question: 'Sa kredite më duhen për të regjistruar semestrin tjetër?',
    source: {
      title: 'Правилник за студии на прв и втор циклус · Член 16',
      type: 'dokument',
    },
  },
  {
    answer:
      'Shërbimi i studentëve është në ndërtesën e ТМФ, pranë laboratorit 117. Punon çdo ditë pune nga ora 09:00 deri në 12:00.',
    question: 'Ku ndodhet shërbimi i studentëve dhe kur punon?',
    source: { title: 'Студентска служба', type: 'pyetje' },
  },
  {
    answer:
      'Kërkesa bëhet përmes [[е-Документи]]. Vërtetimi elektronik është falas, ndërsa ai në letër kushton 100 denarë dhe merret kur të njoftohesh në e-mailin studentor.',
    question: 'Si ta marr vërtetimin për student të rregullt?',
    source: { title: 'Потврди и уверенија', type: 'pyetje' },
  },
];

const TURKISH: readonly Exchange[] = [
  {
    answer:
      'Tüm zorunlu dersleri geçmen ve üç yıllık programda 180, dört yıllık programda 240 AKTS kazanman, ayrıca öğrenci stajının kayda geçmiş olması gerekir. „Дипломска работа“ (bitirme tezi) dersine kaydolup onaylanmış bir konuyu savunman da gerekir.',
    question: 'Mezuniyet koşulları nelerdir?',
    source: { title: 'Постапка за дипломирање', type: 'soru' },
  },
  {
    answer:
      'Evet, dersler başladıktan sonra en geç iki hafta içinde. Başvuru [[е-Документи]] üzerinden, hangi dersi hangisiyle değiştirdiğin yazılarak yapılır. Ücret 1.500 denardır ve her ders için ayrı başvuru gerekir.',
    question: 'Yarıyıl kaydından sonra seçmeli dersimi değiştirebilir miyim?',
    source: { title: 'Промена на предмет', type: 'soru' },
  },
  {
    answer:
      "Önceden kazanılmış asgari kredi koşulu yok. En az 21, en çok 35 AKTS'ye, onaylı başvuruyla 40'a kadar kaydolabilirsin; yalnızca ön koşullarını sağladığın dersleri alabilirsin.",
    question: 'Bir sonraki yarıyıla kaydolmak için kaç krediye ihtiyacım var?',
    source: {
      title: 'Правилник за студии на прв и втор циклус · Член 16',
      type: 'belge',
    },
  },
  {
    answer:
      'Öğrenci işleri ТМФ binasında, 117 numaralı laboratuvarın yanında. Her iş günü 09.00-12.00 arasında açık.',
    question: 'Öğrenci işleri nerede ve ne zaman açık?',
    source: { title: 'Студентска служба', type: 'soru' },
  },
  {
    answer:
      'Başvuru [[е-Документи]] üzerinden yapılır. Elektronik belge ücretsizdir, basılı belge 100 denardır ve öğrenci e-postana gelen bildirime göre teslim alınır.',
    question: 'Öğrenci belgesini nasıl alırım?',
    source: { title: 'Потврди и уверенија', type: 'soru' },
  },
];

export const EXCHANGES: Record<Language, readonly Exchange[]> = {
  en: ENGLISH,
  mk: MACEDONIAN,
  sq: ALBANIAN,
  tr: TURKISH,
};
