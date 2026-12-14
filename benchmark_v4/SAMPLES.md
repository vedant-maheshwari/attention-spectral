# Benchmark v4: compositional multi-hop (samples)

48 facts per prompt, 8 candidates, 9 relation types, prompt length 2147±15 characters at every hop.
Regenerate with `python3 make_compositional_benchmark.py --out data`.

## Shortcut audit (pilot split, 1400 items)

| heuristic | accuracy | chance |
|---|---|---|
| pick anyone who is the <last relation> of someone | 0.143 | 0.125 |
| match the relation path backwards, ignore who it starts from | 0.303 | 0.125 |
| candidate mentioned first | 0.086 | 0.125 |

Matching the relation path without tracking the start person reaches 1/3 (answer vs two parallel paths). Only binding the start person gets above that.

## Hop 1 (nested)

**Question:** Who is the coach of Olga Lowry?

**Path:** Olga Lowry --coach--> Dmitri Coyle

**Candidates:** Jonas Brecht (parallel), Sven Frisk (random), Vera Nash (hop_plus_1), Cato Yorke (random), Olga Lowry (hop_minus_1), Cyrus Pascoe (parallel), Dmitri Coyle (answer), Ursula Fenwick (parallel)

<details><summary>Full prompt</summary>

```
Facts:
Olga Lowry has Elio Gale as a mentor.
Ulla Ulvik reports to Wren Kerrigan.
Vera Nash's teeth are looked after by Bram Sandor.
The coach of Kofi Merrin is Sven Frisk.
Xavi Dorsey coaches Hedda Vane.
Freya Dunmore's accountant is Joel Pell.
Ivo Elmstead's accountant is Freya Dunmore.
Sven Frisk sees Silas Rourke for dental care.
Ivo Elmstead goes to Juno Mordaunt for medical care.
The teacher of Leon Pryor is Zane Quist.
The accountant of Faye Dahl is Petra Novak.
The mentor of Mara Ivers is Kofi Merrin.
Bianca Drummond is Dmitri Coyle's doctor.
The coach of Rafael Hask is Mika Eskel.
The lawyer of Ursula Fenwick is Ulla Ulvik.
Otto Ambler manages Cyrus Pascoe.
The coach of Sven Frisk is Ivo Elmstead.
Dmitri Coyle trains under coach Vera Nash.
The teacher of Bodil Brask is Greta Varga.
The teacher of Hugo Crane is Umar Rennick.
At work, Hedda Vane reports directly to Edith Voss.
Anouk Marlow represents Cato Yorke.
Yusuf Kemp trains under coach Ursula Fenwick.
The landlord of Quin Birk is Paulo Halden.
Yara Grell trains under coach Cyrus Pascoe.
Jonas Brecht coaches Ines Bexley.
Ulla Ulvik has Hedda Vane as a mentor.
Silas Rourke's teeth are looked after by Yvette Lund.
Selma Garrow is Greta Varga's dentist.
The manager of Ursula Fenwick is Dara Sallow.
Vidar Ellery coaches Cyrus Pascoe.
Mika Eskel is mentored by Hugo Crane.
Nadia Rask reports to Helga Everard.
Kasper Falk represents Elio Gale.
The landlord of Cato Yorke is Faye Dahl.
The doctor of Bianca Drummond is Leon Pryor.
The teacher of Greta Varga is Rosa Tarrant.
Zora Thorne's teeth are looked after by Wanda Nyberg.
The accountant of Jonas Brecht is Nadia Rask.
Quin Birk does Vera Nash's taxes.
The accountant of Nadia Rask is Isak Wexley.
The coach of Olga Lowry is Dmitri Coyle.
The accountant of Mara Ivers is Elsa Calder.
Yusuf Kemp hired Zora Thorne as a lawyer.
Anouk Marlow goes to Delia Jarvik for medical care.
The coach of Greta Varga is Cato Yorke.
The dentist of Jonas Brecht is Rafael Hask.
Yara Grell goes to Boris Kessler for medical care.

Question: Who is the coach of Olga Lowry? Reply with only the person's full name.
Answer:
```

</details>

## Hop 2 (nested)

**Question:** Who is the lawyer of the manager of Yusuf Rennick?

**Path:** Yusuf Rennick --manager--> Quin Frisk --lawyer--> Naomi Tallis

**Candidates:** Cato Sallow (random), Ursula Whitlow (hop_plus_1), Bodil Rourke (parallel), Greta Kerrigan (parallel), Faye Hollis (wrong_branch), Quin Frisk (hop_minus_1), Xavi Thorne (random), Naomi Tallis (answer)

<details><summary>Full prompt</summary>

```
Facts:
Ursula Whitlow pays Milo Sandor to handle the accounts.
Viktor Coyle trains under coach Gustav Lund.
The coach of Agnes Vane is Wanda Ostrand.
The teacher of Ronja Ingram is Lena Ellery.
Xavi Thorne represents Petra Drummond.
Arjun Gale represents Xavi Thorne.
Hugo Dorsey coaches Bodil Rourke.
At work, Viktor Coyle reports directly to Wren Harrow.
Vera Wexley teaches Boris Kemp.
Wren Harrow is represented by Greta Kerrigan.
Naomi Tallis represents Quin Frisk.
Igor Zeller is a patient of Orla Calder.
Gustav Lund goes to Ulla Halden for medical care.
The teacher of Wren Harrow is Felix Voss.
Willem Varga does Yusuf Rennick's taxes.
Ursula Whitlow represents Naomi Tallis.
Hedda Dahl does Faye Hollis's taxes.
Yvette Stroud trains under coach Emil Dunmore.
Anouk Brecht manages Greta Kerrigan.
Abel Ashby trains under coach Leon Quist.
Viktor Coyle is taught by Dorian Fenwick.
The accountant of Arjun Gale is Pia Falk.
Petra Drummond is Gideon Jessop's doctor.
The manager of Gideon Jessop is Jonas Eskel.
At work, Abel Ashby reports directly to Ivo Crane.
Mateo Nash is Cato Sallow's landlord.
Yvette Stroud hired Cato Sallow as a lawyer.
Paulo Rask is coached by Lotte Tarrant.
The mentor of Greta Kerrigan is Igor Zeller.
Ronja Ingram represents Emil Dunmore.
Tobias Kessler mentors Ursula Whitlow.
Naomi Tallis's teeth are looked after by Paulo Rask.
Tarek Mordaunt teaches Umar Novak.
Jasper Orme mentors Faye Hollis.
Cato Sallow sees Oskar Yorke for dental care.
Agnes Vane manages Yvette Stroud.
Xavi Thorne is a patient of Boris Kemp.
Willem Varga has Sana Hask as a mentor.
Yara Brask trains under coach Yvette Stroud.
Ines Lowry manages Umar Novak.
At work, Yusuf Rennick reports directly to Quin Frisk.
Willem Varga hired Faye Hollis as a lawyer.
Ivo Crane is represented by Bodil Rourke.
The accountant of Lena Ellery is Elsa Pryor.
Bodil Rourke rents from Umar Novak.
The accountant of Willem Varga is Sven Grell.
At work, Quin Frisk reports directly to Cyrus Bexley.
Dara Merrin represents Orla Calder.

Question: Who is the lawyer of the manager of Yusuf Rennick? Reply with only the person's full name.
Answer:
```

</details>

## Hop 3 (nested)

**Question:** Who is the coach of the dentist of the coach of Mika Wexley?

**Path:** Mika Wexley --coach--> Valeria Elmstead --dentist--> Ivo Fenwick --coach--> Calla Zeller

**Candidates:** Wren Calder (random), Faye Rask (parallel), Ivo Fenwick (hop_minus_1), Mateo Harrow (hop_plus_1), Calla Zeller (answer), Bram Tallis (parallel), Felix Drummond (wrong_branch), Tobias Ingram (random)

<details><summary>Full prompt</summary>

```
Facts:
Mika Wexley has Petra Grell as a mentor.
Faye Rask goes to Bodil Lowry for medical care.
Faye Rask coaches Gideon Mordaunt.
Sana Rourke sees Delia Everard for dental care.
Xavi Bexley is coached by Agnes Jessop.
The manager of Olga Lund is Gwen Corvin.
Kira Halden mentors Wren Calder.
Olga Lund teaches Igor Voss.
Kasper Pell teaches Felix Drummond.
Orla Ellery is Otto Yates's doctor.
The manager of Felix Drummond is Wanda Eskel.
Mateo Harrow's teeth are looked after by Igor Voss.
The dentist of Agnes Jessop is Gideon Mordaunt.
The landlord of Calla Zeller is Gustav Garrow.
Ivo Fenwick is Valeria Elmstead's dentist.
Yara Ostrand hired Clara Varga as a lawyer.
Gustav Garrow pays Jasper Stroud to handle the accounts.
Dmitri Tarrant trains under coach Tobias Ingram.
Zane Gale teaches Faye Rask.
Viktor Yorke is Quin Frisk's doctor.
Yara Ostrand teaches Tobias Ingram.
Tarek Orme represents Rosa Ashby.
Vidar Ulvik coaches Yara Ostrand.
The coach of Delia Everard is Bram Tallis.
Rhea Kemp's teeth are looked after by Ursula Novak.
Dmitri Tarrant does Lena Jarvik's taxes.
Hugo Falk is Ivo Fenwick's dentist.
Lotte Ivers represents Valeria Elmstead.
The coach of Mateo Harrow is Kofi Lisle.
The coach of Mika Wexley is Valeria Elmstead.
Hugo Falk is represented by Sven Nyberg.
Calla Zeller coaches Ivo Fenwick.
Agnes Jessop is represented by Yvette Kessler.
Valeria Elmstead's accountant is Otto Yates.
Anouk Crane manages Wendel Quist.
Calla Zeller trains under coach Mateo Harrow.
Tarek Orme is coached by Wren Calder.
Wren Calder hired Bianca Brecht as a lawyer.
Otto Yates's teeth are looked after by Mara Dorsey.
The accountant of Tobias Ingram is Theo Dunmore.
Cato Hask is Ursula Novak's doctor.
Kofi Lisle is taught by Dorian Birk.
Otto Yates trains under coach Felix Drummond.
Ursula Novak's teeth are looked after by Quin Frisk.
Bram Tallis is represented by Zelda Coyle.
Rhea Kemp is Bram Tallis's landlord.
The coach of Joel Ambler is Sana Rourke.
The coach of Igor Voss is Wendel Quist.

Question: Who is the coach of the dentist of the coach of Mika Wexley? Reply with only the person's full name.
Answer:
```

</details>

## Hop 4 (nested)

**Question:** Who is the doctor of the manager of the mentor of the teacher of Quin Hask?

**Path:** Quin Hask --teacher--> Juno Sandor --mentor--> Milo Gale --manager--> Silas Ambler --doctor--> Theo Fenwick

**Candidates:** Priya Kerrigan (wrong_branch), Orla Quist (parallel), Silas Ambler (hop_minus_1), Isak Drummond (parallel), Viktor Varga (hop_plus_1), Theo Fenwick (answer), Wanda Kessler (random), Igor Pryor (random)

<details><summary>Full prompt</summary>

```
Facts:
Umar Jarvik sees Calla Crane for dental care.
The lawyer of Dorian Kemp is Zora Birk.
The dentist of Oskar Stroud is Pia Coyle.
Igor Pryor sees Rhea Garrow for dental care.
Umar Jarvik has Nora Rask as a mentor.
Ivo Dahl coaches Orla Quist.
Dorian Kemp coaches Silas Ambler.
The teacher of Quin Hask is Juno Sandor.
The doctor of Kasper Sallow is Priya Kerrigan.
Wren Bexley is Yara Falk's landlord.
The coach of Isak Drummond is Greta Harrow.
The teacher of Paulo Voss is Hedda Corvin.
At work, Farah Elmstead reports directly to Bram Ashby.
Linus Ellery mentors Theo Fenwick.
Milo Gale reports to Silas Ambler.
Gwen Lowry represents Isak Drummond.
Yara Falk mentors Quin Hask.
Ulla Pell has Rafael Merrin as a mentor.
The dentist of Otto Rourke is Agnes Mordaunt.
Orla Quist is a patient of Delia Tallis.
Juno Sandor is a patient of Leon Dunmore.
The mentor of Juno Sandor is Milo Gale.
The landlord of Igor Pryor is Boris Grell.
Otto Rourke goes to Orla Quist for medical care.
Ursula Dorsey mentors Tova Yorke.
Agnes Mordaunt's accountant is Arjun Aldous.
The doctor of Priya Kerrigan is Elsa Ingram.
Liam Lund is mentored by Tarek Wexley.
At work, Nora Rask reports directly to Otto Rourke.
Viktor Varga is mentored by Nadia Brecht.
Dmitri Ivers represents Wanda Kessler.
The landlord of Liam Lund is Ulla Pell.
The lawyer of Greta Harrow is Wendel Frisk.
Kasper Sallow hired Tobias Vane as a lawyer.
Ursula Dorsey goes to Wanda Kessler for medical care.
The landlord of Zora Birk is Gustav Orme.
Kasper Sallow does Milo Gale's taxes.
At work, Hugo Tarrant reports directly to Freya Hollis.
The doctor of Theo Fenwick is Viktor Varga.
Igor Pryor is Pia Coyle's doctor.
Sana Ulvik manages Juno Sandor.
Liam Lund does Viktor Varga's taxes.
Zane Ostrand is Priya Kerrigan's dentist.
Hedda Corvin is mentored by Hugo Tarrant.
Isak Drummond is Freya Hollis's doctor.
Theo Fenwick is Silas Ambler's doctor.
Elio Novak takes lessons from Umar Jarvik.
Wanda Kessler is coached by Farah Elmstead.

Question: Who is the doctor of the manager of the mentor of the teacher of Quin Hask? Reply with only the person's full name.
Answer:
```

</details>

## Hop 5 (nested)

**Question:** Who is the mentor of the teacher of the dentist of the coach of the dentist of Leon Lisle?

**Path:** Leon Lisle --dentist--> Jonas Calder --coach--> Bianca Yates --dentist--> Elsa Stroud --teacher--> Zora Sallow --mentor--> Hugo Coyle

**Candidates:** Igor Jarvik (random), Zora Sallow (hop_minus_1), Hugo Coyle (answer), Gustav Voss (hop_plus_1), Juno Gale (random), Farah Orme (wrong_branch), Vera Rennick (parallel), Joel Rask (parallel)

<details><summary>Full prompt</summary>

```
Facts:
Tarek Elmstead is Zane Ambler's landlord.
Zelda Brask is taught by Nico Everard.
Faye Nash trains under coach Mara Frisk.
The mentor of Lena Kessler is Farah Orme.
Bodil Ashby is Vera Rennick's landlord.
Naomi Ivers is Bianca Yates's landlord.
Cyrus Hask is Orla Fenwick's doctor.
Linus Dahl is Gustav Voss's dentist.
Tobias Pascoe does Joel Rask's taxes.
Farah Orme is mentored by Tova Garrow.
Gustav Voss mentors Hugo Coyle.
Zora Sallow sees Agnes Sandor for dental care.
Ulla Pryor coaches Sana Varga.
The mentor of Cyrus Hask is Juno Gale.
Vidar Rourke is Gustav Voss's doctor.
Jonas Calder is coached by Bianca Yates.
Edith Jessop goes to Gideon Halden for medical care.
Zane Ambler mentors Jonas Calder.
The dentist of Olga Ingram is Zelda Brask.
Igor Jarvik has Edith Jessop as a mentor.
Kira Marlow trains under coach Milo Brecht.
Bianca Yates sees Elsa Stroud for dental care.
Otto Thorne has Vera Rennick as a mentor.
Hugo Coyle mentors Zora Sallow.
The dentist of Selma Kemp is Ivo Ulvik.
Sana Varga teaches Leon Lisle.
The mentor of Liam Zeller is Igor Jarvik.
Juno Gale hired Mateo Corvin as a lawyer.
Igor Jarvik rents a flat owned by Wendel Whitlow.
Joel Rask's teeth are looked after by Kira Marlow.
Leon Lisle's teeth are looked after by Jonas Calder.
Elsa Stroud's teeth are looked after by Elio Mordaunt.
The coach of Ivo Ulvik is Olga Ingram.
Zora Sallow teaches Elsa Stroud.
The lawyer of Farah Orme is Dorian Vane.
The mentor of Selma Kemp is Hedda Hollis.
Calla Eskel is taught by Otto Thorne.
Vera Rennick is represented by Silas Grell.
Rosa Aldous manages Orla Fenwick.
Lena Kessler is Elsa Stroud's landlord.
At work, Arjun Harrow reports directly to Liam Zeller.
Juno Gale is coached by Xavi Bexley.
The dentist of Mara Frisk is Calla Eskel.
Selma Kemp goes to Viktor Yorke for medical care.
Faye Nash is Yvette Dunmore's dentist.
The mentor of Dorian Vane is Theo Novak.
Hugo Coyle's accountant is Isak Drummond.
Nico Everard has Joel Rask as a mentor.

Question: Who is the mentor of the teacher of the dentist of the coach of the dentist of Leon Lisle? Reply with only the person's full name.
Answer:
```

</details>

## Hop 6 (nested)

**Question:** Who is the teacher of the coach of the landlord of the dentist of the mentor of the coach of Rhea Ellery?

**Path:** Rhea Ellery --coach--> Vidar Kemp --mentor--> Linus Varga --dentist--> Wendel Everard --landlord--> Wren Ivers --coach--> Jasper Quist --teacher--> Bodil Coyle

**Candidates:** Jasper Quist (hop_minus_1), Olga Nyberg (wrong_branch), Bodil Coyle (answer), Priya Lund (parallel), Otto Falk (parallel), Nadia Sallow (hop_plus_1), Oskar Calder (random), Yara Crane (random)

<details><summary>Full prompt</summary>

```
Facts:
Cyrus Kerrigan has Hana Birk as a mentor.
Juno Thorne coaches Olga Nyberg.
The landlord of Jonas Stroud is Tobias Hask.
The accountant of Jasper Quist is Dmitri Rourke.
The teacher of Xavi Ulvik is Yara Crane.
The dentist of Hana Birk is Willem Aldous.
Oskar Calder pays Arjun Brask to handle the accounts.
Priya Lund is coached by Igor Yates.
Bodil Coyle hired Nico Pryor as a lawyer.
Wendel Everard is Linus Varga's dentist.
Rhea Ellery is coached by Vidar Kemp.
Yusuf Hollis teaches Olga Nyberg.
Wanda Pell trains under coach Pia Ambler.
Olga Nyberg teaches Elio Dahl.
Bianca Lowry is represented by Xavi Ulvik.
Sana Garrow's teeth are looked after by Jonas Stroud.
Vera Pascoe is coached by Ulla Fenwick.
Wanda Pell is Willem Aldous's landlord.
Lotte Grell teaches Rhea Ellery.
Leon Jarvik mentors Wendel Everard.
The lawyer of Abel Tallis is Ursula Orme.
Otto Falk is coached by Milo Zeller.
The teacher of Theo Dunmore is Otto Falk.
Oskar Calder is represented by Orla Rask.
Sven Halden's accountant is Greta Kessler.
Kofi Novak is Vidar Kemp's doctor.
The teacher of Bodil Coyle is Nadia Sallow.
Wendel Everard rents a flat owned by Wren Ivers.
Vidar Kemp is mentored by Linus Varga.
Emil Bexley is Nadia Sallow's doctor.
The teacher of Priya Lund is Zora Tarrant.
Farah Brecht is taught by Oskar Calder.
Nadia Sallow trains under coach Hedda Jessop.
Bram Elmstead is Hana Birk's doctor.
Linus Varga trains under coach Elsa Nash.
Wren Ivers trains under coach Jasper Quist.
Ronja Voss does Yara Crane's taxes.
Ines Ashby teaches Zora Tarrant.
Wren Ivers's teeth are looked after by Elio Dahl.
Edith Merrin represents Otto Falk.
Pia Ambler takes lessons from Priya Lund.
The coach of Agnes Drummond is Cyrus Kerrigan.
The coach of Yara Crane is Sven Halden.
Bodil Coyle teaches Jasper Quist.
The manager of Wren Ivers is Yvette Yorke.
Tobias Hask is coached by Theo Dunmore.
The mentor of Abel Tallis is Farah Brecht.
Ulla Fenwick is mentored by Sana Garrow.

Question: Who is the teacher of the coach of the landlord of the dentist of the mentor of the coach of Rhea Ellery? Reply with only the person's full name.
Answer:
```

</details>

## Hop 7 (nested)

**Question:** Who is the teacher of the manager of the lawyer of the landlord of the accountant of the mentor of the dentist of Jasper Dahl?

**Path:** Jasper Dahl --dentist--> Dorian Brask --mentor--> Ulla Wexley --accountant--> Joel Marlow --landlord--> Nico Ivers --lawyer--> Mateo Elmstead --manager--> Priya Thorne --teacher--> Igor Kemp

**Candidates:** Kasper Stroud (random), Priya Thorne (hop_minus_1), Nadia Gale (random), Arjun Ambler (wrong_branch), Isak Rennick (hop_plus_1), Tarek Corvin (parallel), Zora Calder (parallel), Igor Kemp (answer)

<details><summary>Full prompt</summary>

```
Facts:
Ulla Wexley mentors Dorian Brask.
Igor Kemp teaches Priya Thorne.
Elio Falk manages Arjun Ambler.
Rhea Zeller takes lessons from Tarek Corvin.
Yara Ostrand is taught by Arjun Ambler.
Mateo Elmstead represents Nico Ivers.
Willem Sallow represents Cyrus Lisle.
The accountant of Nadia Gale is Ronja Whitlow.
Jasper Dahl rents from Orla Lund.
Edith Pascoe mentors Mateo Elmstead.
Olga Sandor is Arjun Ambler's dentist.
Ulla Wexley's teeth are looked after by Wanda Rourke.
Paulo Dunmore sees Leon Ashby for dental care.
Silas Drummond rents a flat owned by Abel Merrin.
Ulla Wexley's accountant is Joel Marlow.
The dentist of Nico Ivers is Dmitri Hask.
The accountant of Bodil Fenwick is Silas Drummond.
Ivo Pell does Joel Marlow's taxes.
Faye Brecht mentors Igor Kemp.
Selma Tallis manages Liam Pryor.
Willem Sallow takes lessons from Nadia Gale.
Sven Tarrant is Nadia Gale's dentist.
The teacher of Mateo Elmstead is Yara Ostrand.
At work, Hedda Grell reports directly to Rhea Zeller.
The lawyer of Tarek Corvin is Delia Ellery.
Elsa Yorke is Dorian Brask's doctor.
Zora Calder teaches Selma Tallis.
At work, Mateo Elmstead reports directly to Priya Thorne.
Kasper Stroud is a patient of Lena Hollis.
Isak Rennick's accountant is Gustav Rask.
Tova Frisk's teeth are looked after by Farah Garrow.
Wren Ingram does Hugo Orme's taxes.
Clara Ulvik is Zora Calder's dentist.
The lawyer of Naomi Nyberg is Liam Pryor.
Wren Ingram rents from Naomi Nyberg.
The dentist of Kasper Stroud is Xavi Vane.
Isak Rennick is a patient of Otto Kerrigan.
The dentist of Priya Thorne is Pia Varga.
The landlord of Joel Marlow is Nico Ivers.
Isak Rennick teaches Igor Kemp.
Ines Eskel has Hugo Orme as a mentor.
Abel Merrin is represented by Hedda Grell.
Farah Garrow is mentored by Bodil Fenwick.
Yusuf Quist does Zora Calder's taxes.
Kasper Stroud teaches Leon Ashby.
Viktor Jessop manages Tarek Corvin.
Jasper Dahl sees Dorian Brask for dental care.
Ines Eskel is Theo Harrow's dentist.

Question: Who is the teacher of the manager of the lawyer of the landlord of the accountant of the mentor of the dentist of Jasper Dahl? Reply with only the person's full name.
Answer:
```

</details>
