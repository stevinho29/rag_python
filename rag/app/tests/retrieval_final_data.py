"""Jeu de données FINAL pour mesurer les performances du retrieval.

Ce jeu ne sert PAS à régler les paramètres : les paramètres et seuils
(`distance_max`, seuils de recall / MRR / précision) sont déterminés sur le
jeu de réglage (`retrieval_test_data.py`), puis appliqués une seule fois ici
pour obtenir une mesure non biaisée.

Même format que le jeu de réglage, mais sujets, entités et formulations
différents pour éviter toute fuite. Chaque document tient dans un seul chunk ;
`id` sert de `source_id`. Plusieurs documents sont des distracteurs proches
d'un sujet interrogé sans répondre à la question.
"""

RETRIEVAL_DOCUMENTS = [
    # ── Géothermie ──
    {
        "id": "fin-01",
        "text": "La centrale géothermique de Kerlan produit 12 mégawatts d'électricité à partir d'une eau puisée à 3 200 mètres de profondeur et chauffée à 165 degrés.",
    },
    {
        "id": "fin-02",
        "text": "Le réseau de chaleur de Kerlan distribue l'eau géothermique à 4 500 logements et à deux hôpitaux, avec 38 kilomètres de canalisations isolées.",
    },
    {
        "id": "fin-03",
        "text": "La centrale géothermique de Kerlan a été forée en 2019 et nécessite un contrôle annuel de la corrosion des tubages par une équipe de quatre ingénieurs.",
    },
    # ── Autres énergies ──
    {
        "id": "fin-04",
        "text": "L'usine d'hydrogène vert d'Orval utilise un électrolyseur de 20 mégawatts et produit environ 8 tonnes d'hydrogène par jour.",
    },
    {
        "id": "fin-05",
        "text": "La centrale à biomasse de Sainte-Aure brûle 90 000 tonnes de déchets de bois par an et fournit de la vapeur à une papeterie voisine.",
    },
    # ── Agriculture ──
    {
        "id": "fin-06",
        "text": "La coopérative de Bellevaux collecte chaque année 14 000 tonnes de blé tendre auprès de 210 exploitations situées dans un rayon de quarante kilomètres.",
    },
    {
        "id": "fin-07",
        "text": "Le silo de la coopérative de Bellevaux est équipé de sondes de température qui préviennent l'échauffement des grains pendant le stockage.",
    },
    {
        "id": "fin-08",
        "text": "Les agriculteurs de la coopérative de Bellevaux reçoivent leur paiement sous quarante-cinq jours, avec une prime pour le blé dont la teneur en protéines dépasse 12 %.",
    },
    {
        "id": "fin-09",
        "text": "Le marché aux bestiaux de Villaret se tient tous les mardis matin et rassemble en moyenne trois cents bovins.",
    },
    # ── Santé ──
    {
        "id": "fin-10",
        "text": "Le service des urgences de l'hôpital de Montfaucon accueille 320 patients par jour et affiche un délai moyen de prise en charge de 28 minutes.",
    },
    {
        "id": "fin-11",
        "text": "L'hôpital de Montfaucon dispose de 540 lits répartis sur sept bâtiments, dont une unité de soins intensifs de 24 lits.",
    },
    {
        "id": "fin-12",
        "text": "Le laboratoire d'analyses de l'hôpital de Montfaucon rend 90 % de ses résultats en moins de deux heures grâce à trois automates de biochimie.",
    },
    {
        "id": "fin-13",
        "text": "La clinique vétérinaire de Montfaucon est ouverte du lundi au samedi et propose une garde téléphonique le dimanche.",
    },
    # ── Éducation ──
    {
        "id": "fin-14",
        "text": "L'université de Hautmont compte 18 000 étudiants inscrits, dont 2 400 étudiants étrangers venus de soixante pays.",
    },
    {
        "id": "fin-15",
        "text": "La bibliothèque universitaire de Hautmont ouvre jusqu'à vingt-deux heures en période d'examens et propose 1 100 places de travail.",
    },
    {
        "id": "fin-16",
        "text": "Les frais d'inscription à l'université de Hautmont s'élèvent à 170 euros en licence et 243 euros en master.",
    },
    # ── Numérique ──
    {
        "id": "fin-17",
        "text": "Le centre de données de Lacroix consomme 6 mégawatts et affiche un indicateur d'efficacité énergétique de 1,25 grâce au refroidissement à l'air extérieur.",
    },
    {
        "id": "fin-18",
        "text": "La chaleur fatale du centre de données de Lacroix est récupérée pour chauffer une piscine municipale et un gymnase voisins.",
    },
    {
        "id": "fin-19",
        "text": "Les développeurs déploient en production au moins deux fois par jour, après passage obligatoire des tests automatiques et d'une revue de code.",
    },
    # ── Distracteur hors sujet ──
    {
        "id": "fin-20",
        "text": "Le festival de jazz de Hautmont se déroule chaque année la première semaine de juillet sur la place de la mairie.",
    },
]

RETRIEVAL_QUESTIONS = [
    {
        "question": "Quelle puissance électrique produit la centrale géothermique de Kerlan et à quelle profondeur puise-t-elle son eau ?",
        "relevant_ids": ["fin-01"],
    },
    {
        "question": "Comment fonctionne la coopérative de Bellevaux : volumes collectés, stockage et conditions de paiement des agriculteurs ?",
        "relevant_ids": ["fin-06", "fin-07", "fin-08"],
    },
    {
        "question": "Quelle est la capacité et l'activité de l'hôpital de Montfaucon, urgences comprises ?",
        "relevant_ids": ["fin-10", "fin-11"],
    },
    {
        "question": "Combien coûte une inscription à l'université de Hautmont et combien d'étudiants y sont accueillis ?",
        "relevant_ids": ["fin-14", "fin-16"],
    },
    {
        "question": "Que devient la chaleur produite par le centre de données de Lacroix et quelle est son efficacité énergétique ?",
        "relevant_ids": ["fin-17", "fin-18"],
    },
    {
        "question": "À quelle fréquence les équipes mettent-elles le code en production et quels contrôles sont obligatoires ?",
        "relevant_ids": ["fin-19"],
    },
]
