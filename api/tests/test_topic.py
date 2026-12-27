import pytest

from app.utils.topic import classify_language, classify_topic, language_is_unclear


@pytest.mark.parametrize(
    ("query", "topic"),
    [
        ("Како се пријавува дипломска работа?", "thesis_diploma"),
        ("Zaboraviv da prijavam ispit, kako naknadno?", "exams_grades"),
        ("Градежен факултет", "other"),
        ("На кој начин?", "other"),
        ("Kade e studentska sluzba?", "offices_locations"),
        ("Kade e studentska služba?", "offices_locations"),
        ("Kade e studentska sluzhba?", "offices_locations"),
        ("Каде е студентската служба?", "offices_locations"),
        ("Mozam li da pauziram edna godina?", "study_status"),
        ("Дали може да се префрлам од Правен на ФИНКИ?", "study_status"),
        ("Kako se bara praksa?", "jobs_internships"),
        ("Како се аплицира за Еразмус?", "student_life"),
        ("До кога поднесувам жалба?", "rules_governance"),
        ("How much is the tuition?", "fees_payments"),
        ("Кое е времето во Охрид?", "other"),
    ],
)
def test_topic_of_a_question(query, topic):
    assert classify_topic(query) == topic


def test_follow_up_takes_the_topic_of_the_latest_question_that_has_one():
    earlier = ["Колку чини школарината?", "Кога се испитите?", "А потоа?"]

    assert classify_topic("Сигурно?", earlier) == "exams_grades"
    assert classify_topic("А распоредот?", earlier) == "schedule_timetable"
    assert classify_topic("Сигурно?", ["Здраво"]) == "other"


@pytest.mark.parametrize(
    ("query", "language"),
    [
        ("Каде е студентската служба?", "mk"),
        ("Kade e studentska sluzba?", "mk"),
        ("Koga e ispitot po MIS?", "mk"),
        ("služba", "mk"),
        ("Where is the student office?", "en"),
        ("How do I enroll in a course?", "en"),
        ("What about e-commerce?", "en"),
        ("2024?", "other"),
        ("Kur është afati i ardhshëm i provimeve?", "sq"),
        ("Kur eshte provimi i radhes?", "sq"),
        ("A ka praktikë për studentët?", "sq"),
        ("Bir yıllık öğrenim ücreti ne kadar?", "tr"),
        ("Sinava kac kez girebilirim?", "tr"),
        ("Öğrenciler için staj var mı?", "tr"),
        # A name does not decide the language.
        ("Koga ima konsultacii kaj Gëzim?", "mk"),
        ("Who is professor Yıldız?", "en"),
    ],
)
def test_language_of_a_question(query, language):
    assert classify_language(query) == language


@pytest.mark.parametrize(
    ("query", "unclear"),
    [
        ("315?", True),
        ("MIS", True),
        ("Calculus 2", True),
        ("Po", True),
        ("Kade?", False),
        ("Koga?", False),
        ("KOGA E ISPITOT?", False),
        ("Što?", False),
        ("МИС", False),
        ("Where is 315?", False),
        ("Каде е 315?", False),
        ("Kade e 315?", False),
        ("Ku ndodhet 315?", False),
        ("315 nerede?", False),
    ],
)
def test_language_is_unclear_without_words_that_tell_it(query, unclear):
    assert language_is_unclear(query) is unclear
