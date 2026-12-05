"""Jeu de données pour mesurer le recall du retrieval.

Chaque document est assez court pour tenir dans un seul chunk. L'`id` sert de
`source_id` à l'ingestion : c'est lui qu'on compare à `relevant_ids`.
Certains documents sont des distracteurs, proches d'un sujet interrogé
mais qui ne répondent pas à la question.
"""

RETRIEVAL_DOCUMENTS = [
    # ── Énergie solaire ──
    {
        "id": "doc-01",
        "text": "La centrale solaire de Marville a une capacité installée de 48 mégawatts et alimente environ 21 000 foyers. Elle a été mise en service en mars 2023.",
    },
    {
        "id": "doc-02",
        "text": "La maintenance de la centrale solaire de Marville est assurée par six techniciens qui nettoient les panneaux et contrôlent les onduleurs.",
    },
    {
        "id": "doc-03",
        "text": "En été, le facteur de charge de la centrale solaire de Marville dépasse 27 %, alors qu'il tombe sous 10 % en décembre.",
    },
    # ── Autres énergies ──
    {
        "id": "doc-04",
        "text": "Le parc éolien de Valmont compte douze turbines pour une puissance totale de 36 mégawatts. Il a été inauguré en 2021.",
    },
    {
        "id": "doc-05",
        "text": "Le barrage hydroélectrique de la Sorne produit 210 gigawattheures par an et sert aussi à réguler les crues de la rivière.",
    },
    # ── Entrepôts ──
    {
        "id": "doc-06",
        "text": "L'entrepôt de Roubaix gère 1 200 palettes par jour avec une équipe de quarante-cinq préparateurs de commandes.",
    },
    {
        "id": "doc-07",
        "text": "Le taux d'erreur de préparation de commandes à l'entrepôt de Roubaix est inférieur à 0,3 % sur les douze derniers mois.",
    },
    {
        "id": "doc-08",
        "text": "L'entrepôt de Roubaix a déployé 18 robots mobiles qui apportent les étagères aux préparateurs et réduisent leurs déplacements.",
    },
    {
        "id": "doc-09",
        "text": "L'entrepôt frigorifique de Nantes stocke des produits frais à une température maintenue entre 2 et 4 degrés.",
    },
    # ── Transport ──
    {
        "id": "doc-10",
        "text": "Les tournées de livraison au départ de Roubaix sont planifiées chaque soir pour le lendemain et desservent en moyenne vingt-deux clients.",
    },
    {
        "id": "doc-11",
        "text": "Le taux de livraison à l'heure atteint 94 % grâce à l'optimisation des itinéraires et à la surveillance du trafic en temps réel.",
    },
    {
        "id": "doc-12",
        "text": "La flotte comprend 70 fourgons électriques utilisés pour les livraisons en centre-ville, avec une autonomie de 250 kilomètres.",
    },
    {
        "id": "doc-13",
        "text": "Les camions diesel de la flotte longue distance font l'objet d'une révision complète tous les 60 000 kilomètres.",
    },
    # ── Ressources humaines ──
    {
        "id": "doc-14",
        "text": "Les salariés bénéficient de vingt-cinq jours de congés payés par an, auxquels s'ajoutent dix jours de RTT.",
    },
    {
        "id": "doc-15",
        "text": "Le télétravail est autorisé jusqu'à deux jours par semaine pour les fonctions support, après accord du responsable.",
    },
    {
        "id": "doc-16",
        "text": "Chaque nouvel employé d'entrepôt suit une formation à la sécurité de trois jours avant de prendre son poste.",
    },
    # ── Informatique et sécurité ──
    {
        "id": "doc-17",
        "text": "Les bases de données sont sauvegardées toutes les nuits et les copies sont conservées pendant trente jours sur un site distant.",
    },
    {
        "id": "doc-18",
        "text": "En cas de panne du centre de données principal, la bascule vers le site de secours doit être effectuée en moins de quatre heures.",
    },
    {
        "id": "doc-19",
        "text": "L'accès aux applications internes exige une authentification à deux facteurs et un mot de passe d'au moins quatorze caractères.",
    },
    # ── Distracteur hors sujet ──
    {
        "id": "doc-20",
        "text": "La cantine du siège propose chaque jour un menu végétarien et ferme à quatorze heures.",
    },
]

RETRIEVAL_QUESTIONS = [
    {
        "question": "Quelle est la puissance de la centrale solaire de Marville et comment sa production varie-t-elle selon la saison ?",
        "relevant_ids": ["doc-01", "doc-03"],
    },
    {
        "question": "Quelles sont les performances de l'entrepôt de Roubaix en matière de préparation de commandes ?",
        "relevant_ids": ["doc-06", "doc-07", "doc-08"],
    },
    {
        "question": "Quels véhicules sont utilisés pour livrer en centre-ville et quelle est leur autonomie ?",
        "relevant_ids": ["doc-12"],
    },
    {
        "question": "Comment l'entreprise protège-t-elle ses données et assure-t-elle la continuité en cas de panne informatique ?",
        "relevant_ids": ["doc-17", "doc-18"],
    },
    {
        "question": "Combien de jours de repos et de télétravail un salarié peut-il avoir ?",
        "relevant_ids": ["doc-14", "doc-15"],
    },
]
