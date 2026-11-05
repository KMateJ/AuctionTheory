# Információ értéke többkörös first-price aukciókban

Kocsis Máté József · 2026. november · a kód és a notebookok: https://github.com/KMateJ/AuctionTheory

A dolgozat témája first-price sealed-bid aukciók többkörös változatainak vizsgálata, különös tekintettel arra az
esetre, amikor az aukció szervezője az egyes körök között a korábbi ajánlatokra vonatkozó információt értékesíthet
a résztvevők számára. Ilyen információ lehet például a beadott ajánlatok valamely percentilise. A vizsgálat
központi kérdése az így értékesített információ gazdasági értéke, valamint annak hatása a résztvevők optimális
licitálási stratégiájára és az aukció szervezőjének bevételére.

**Vizsgálandó kérdések:**

1. Van-e pozitív értéke a korábbi ajánlatokra vonatkozó információnak a licitálók számára, és hogyan határozható meg ennek nagysága?
2. Milyen feltételek mellett optimális egy résztvevő számára információt vásárolni?
3. Hogyan változik az egyensúly, ha az információ több résztvevő számára is elérhető?
4. Hogyan általánosítható a modell több körre és N résztvevőre, illetve milyen speciális esetekben adható analitikus megoldás?
5. Hogyan változik az információ értéke procurement aukciók esetén?
6. Mekkora többletbevételt érhet el az aukció szervezője az információ értékesítésével, illetve procurement esetben milyen mértékű költségcsökkentés érhető el?

## 1. Hol tartok

**Egykörös eredmények:** a riválisokról szóló információ (percentilis-jel) értékére és árazására az egykörös
változatban kész eredményeim vannak
(1–7. notebook): az információ értéke szigorúan pozitív, a nagy értékű licitálóknál koncentrálódik,
monopolárral eladható (az információszerzés aukciós irodalmához: Milgrom 1981, Persico 2000), és a versenyzők számával (n) nagyon gyorsan csökken (n = 2-ről n = 12-re kb. 200-szorosan).
A „erős riválisok" jelet (q = 75) következetesen a legtöbbre értékelik.

**A fő eredmény eddig (egzakt, 1. állítás):** az október 30-án kapott kétkörös kieséses mechanizmus (felső 50% jut tovább, kötelező újralicit ±10%-on belül; `docs/two_stage_model.md`, 8. notebook) ismert privát értékek mellett *semleges* (a bizonyítás a bevétel-ekvivalencia tételre épül: Myerson 1981, Riley–Samuelson 1981): a
második körös licit megegyezik az egykörös egyensúlyi licittel, (n−1)/n · v, az allokáció hatékony, a bevétel
minden n, kiesési arány és sávszélesség mellett (n−1)/(n+1). Az első körös licit csak a sáv erejéig van
meghatározva (egy intervallumon belül bármi egyensúly). Vagyis a mechanizmus önmagában bevétel-semleges,
a paraméter-sweep csak numerikus validációként érdekes. A tartalom abból jön, ami a semlegességet megtöri.

**Választott továbblépés (A irány):** a licitálók csak *becslik* a saját értéküket, és a két kör között
költséggel megtudhatják a pontos értéket (Compte és Jehiel 2007 gondolata a konzulens által adott mechanizmusban; a kétkörös, indikatív licites formátumokhoz: Ye 2007, Quint–Hendricks 2018).
Ez már nem semleges: a formátum megváltoztatja, hogy ki tanul, és a bevétel, jólét, hatékonyság mind
mozog a paraméterekkel (`docs/own_value_model.md`, 10. notebook).

## 2. Eddigi eredmények röviden

1. **Semlegességi állítás** (egzakt bizonyítás bevétel-ekvivalenciával, k = 2-re ODE-ellenőrzéssel is; a visszajelzés szerepéhez first-price aukcióban: Esponda 2008) és
   numerikus solver, amely az egzakt megoldást reprodukálja n ∈ {3,4,6,8}, α ∈ {¼,½,¾}, δ ∈ [0, 0.5] mellett.
2. **Riválisokról szóló információ a sáv alatt** (feltáró, egy vevő): az információ értékét a sávszélesség
   korlátozza (δ = 0-nál nulla), és függ attól, hogy az első körös licit a sávon belül hol áll; a nagy értékű
   licitálók lefelé akarnak mozogni, a közepesek mindkét irányba. Ha árulnak információt, az első körös
   stratégia már nem lineáris, az első kör pozicionálási játékká válik.
3. **Saját értékről szóló költséges információ** (n = 4, σ = 0.25, közelítő egyensúly ε ≈ 10⁻² tanúsítvánnyal, a diszkretizált játékot dual averaging módszerrel megoldva: Bichler, Fichtl és Oberlechner 2023):
   egykörös aukcióban az olcsó információ *csökkenti* a szervező bevételét (0.60 → 0.58) és növeli a jólétet;
   a kétkörös formátumban csak a továbbjutók vesznek, kevesebben, mint egykörösben, a jólét alacsonyabb; a
   ±10%-os sáv tovább csökkenti a vásárlást és a hatékonyságot. **Sáv nélkül az első körnek nincs szimmetrikus
   egyensúlya**, ha később érkezhet információ (mindenki túl akar licitálni, hogy bennmaradjon) — a ±10%-os
   szabály az, ami az első körnek tartalmat ad. Ez szerintem a dolgozat egyik legjobb pontja.
4. Irodalomjegyzék elkezdve (`references.bib`, lásd a Források szakaszt); a Compte–Jehiel és Esponda cikkeket a
   working-paper változatból dolgoztam fel, a folyóirat-adatok ellenőrzése még hátravan.

## 3. Kérdések és opciók — ezekről beszélnék

1. **Fő vonal.** Jelenleg az A irány (saját értékről szóló információ) a fő modell, az eredeti terv (riválisokról
   szóló információ eladása a körök között) mellékág. Jó így, vagy a konzulens szerint az eredeti
   „információ-eladás" legyen a fő vonal és az A irány a kiegészítés?
2. **Mi legyen az információtermék a sávos mechanizmusban?** (a) a szervező eladja a riválisok első körös
   licitjeinek egy percentilisét (eredeti terv), (b) a licitáló a saját értékét tanulja meg (A irány), (c) mindkettő
   egy modellben (nehéz, szerintem túl sok dec. 11-ig).
3. **Analitikus rész.** Két jelölt: (a) k = 2 továbbjutónál a vásárlási küszöb zárt alakja a kétkörös játékban,
   (b) rendstatisztika-jel (S = a riválisok k-adik legnagyobb értéke) az egykörös modellben, ahol az informált
   licitáló feladata zárt alakban megoldható. Melyik éri meg jobban? Egy tiszta állítás elég-e, vagy kettő kellene?
4. **Numerikus standard.** A kétkörös játékot csak közelítő egyensúlyként tudom megoldani (ε ≈ 10⁻², a legjobb
   típus kifizetésének kb. 4%-a), és a solver bevételi torzítása mérhető (+0.003). A sávos eset bevétele ezen
   belül van, így „a sáv növeli-e a bevételt" kérdést most nem tudom eldönteni. Elfogadható-e ez a pontosság
   a dolgozatban megfelelő címkézéssel, vagy fektessek még időt a solverbe (finomabb rács, hosszabb futás)?
5. **Procurement (beszerzési) változat.** Benne legyen önálló fejezetként, vagy csak megjegyzés szintjén
   (a fordított aukció a sáv százalékos aszimmetriája miatt nem triviálisan ugyanaz)?

## Források

- Bergemann, D. és Välimäki, J. (2002): Information Acquisition and Efficient Mechanism Design. *Econometrica*, 70(3), 1007–1033.
- Bichler, M., Fichtl, M. és Oberlechner, M. (2023): Computing Bayes–Nash Equilibrium Strategies in Auction Games via Simultaneous Online Dual Averaging. *Operations Research*.
- Compte, O. és Jehiel, P. (2007): Auctions and Information Acquisition: Sealed-Bid or Dynamic Formats? *RAND Journal of Economics*, 38(2), 355–372.
- Esponda, I. (2008): Information Feedback in First Price Auctions. *RAND Journal of Economics*, 39(2), 491–508.
- Kagel, J. H., Pevnitskaya, S. és Ye, L. (2008): Indicative Bidding: An Experimental Analysis. *Games and Economic Behavior*, 62(2), 697–721.
- Krishna, V. (2009): *Auction Theory*, 2. kiadás. Academic Press.
- Lee, T. K. (1984): Incomplete Information, High-Low Bidding and Public Information in First Price Auctions. *Management Science*, 30(12), 1490–1496.
- Milgrom, P. R. (1981): Rational Expectations, Information Acquisition, and Competitive Bidding. *Econometrica*, 49(4), 921–943.
- Milgrom, P. R. és Weber, R. J. (1982): A Theory of Auctions and Competitive Bidding. *Econometrica*, 50(5), 1089–1122.
- Myerson, R. B. (1981): Optimal Auction Design. *Mathematics of Operations Research*, 6(1), 58–73.
- Perry, M., Wolfstetter, E. és Zamir, S. (2000): A Sealed-Bid Auction that Matches the English Auction. *Games and Economic Behavior*, 33(2), 265–273.
- Persico, N. (2000): Information Acquisition in Auctions. *Econometrica*, 68(1), 135–148.
- Quint, D. és Hendricks, K. (2018): A Theory of Indicative Bidding. *American Economic Journal: Microeconomics*, 10(2), 118–151.
- Riley, J. G. és Samuelson, W. F. (1981): Optimal Auctions. *American Economic Review*, 71(3), 381–392.
- Ye, L. (2007): Indicative Bidding and a Theory of Two-Stage Auctions. *Games and Economic Behavior*, 58(1), 181–207.

## Ábrák (docs/abrak/mailhez/)

1. `1_info_erteke_vs_n.png` — a riválisokról szóló információ értéke a licitálók számának függvényében (egykörös
   modell): n = 2-ről n = 12-re kb. 200-szoros zuhanás; a q = 75 („erős riválisok") jel mindig a legértékesebb.
2. `2_info_erteke_sajat_ertek_szerint.png` — az információ értéke a licitáló saját értékének függvényében (n = 4):
   v ≈ 0.6 alatt gyakorlatilag nulla, fölötte meredeken nő. Ezért a vásárlási döntés típusfüggő, és a monopolár a
   felső tartományt célozza.
3. `3_sav_korlatozza_az_info_erteket.png` — a körök között eladott jel átlagos értéke a sávszélesség (δ)
   függvényében a kétkörös mechanizmusban. A sáv felülről korlátozza az értéket (pontozott: sáv nélkül), és az
   számít, hogy a sáv melyik irányba enged mozogni: ha csak lefelé (bal), az érték kétszerese annak, mintha csak
   felfelé (jobb).
4. `4_sav_es_elso_koros_pozicio.png` — az első körös licit sávon belüli helye választás: a nagy értékű licitálók
   lefelé akarnak teret, a közepesek mindkét irányba; a típusonként optimális pozíció (piros) visszanyeri a sáv
   miatt elvesző érték egy részét. Következmény: információ-eladás mellett az első körös stratégia nem lineáris.
5. `5_kereslet_es_info_bevetel_a_sav_alatt.png` — a q = 75 jel kereslete és a szervező információs bevétele az ár
   függvényében, sávszélességenként (201 pontos értékrács): az optimális ár és a bevétel a sávval együtt nő,
   δ = 0.10-nél jóval a sáv nélküli szint alatt marad.
6. `6_sajat_ertek_info_ki_vasarol.png` — saját értékről szóló költséges információ (c = 0.02): ki vásárol az
   egykörös és a kétkörös formátumban, és a második körös licitek sáv nélkül, illetve sávval.
7. `7_sajat_ertek_info_formatumok.png` — ugyanez az információs költség függvényében: vásárlók száma, szervezői
   bevétel, jólét. A kétkörös formátumban kevesebben tanulnak, a sáv tovább csökkenti; a sávos bevétel 0.6 fölötti
   többlete a solver torzításán belül van, ezért még nem értelmezhető.
