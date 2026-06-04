# B2 Context-Use Failure Examples

## A_ANSWER_NOT_IN_CONTEXT

- query_id: `2dc690ba0bdc11eba7f7acde48001122`
  question: What is the place of birth of the performer of song Changed It?
  gold answer: Port of Spain
  prediction: Motherland is the place of one's birth, the place of one's ancestors, or the place of origin of an ethnic group.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

- query_id: `462bb642099211ebbdb0ac1f6bf848b6`
  question: Are Marufabad and Nasamkhrali both located in the same country?
  gold answer: no
  prediction: Lubnowy is part of the name of two villages, both located in Gmina Susz, within Iława County, Warmian- Masurian Voivodeship, Poland:
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `551e024408a611ebbd7fac1f6bf848b6`
  question: Do both films Interview With A Hitman and The Last Coupon have the directors from the same country?
  gold answer: yes
  prediction: Perry Bhandal( born 12 January 1968) is a British film director, screenwriter, and producer of the films" Interview with a Hitman"&'' and author of _prelude a collection of short stories and artwork.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

- query_id: `33f51d7e0bde11eba7f7acde48001122`
  question: What nationality is the director of film Blood Street?
  gold answer: Chinese
  prediction: Blood Street is a 1988 film co-directed by Leo Fong.
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `d6898f78089511ebbd75ac1f6bf848b6`
  question: Are Vasilyevsky Island and Preobrazheniya Island located in the same country?
  gold answer: yes
  prediction: Vasilyevsky Island( Vasilyevsky Ostrov, V.O.) is an island in St.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

- query_id: `006d81bc0bde11eba7f7acde48001122`
  question: What nationality is the performer of song When The Stars Go Blue?
  gold answer: America
  prediction: "When The Stars Go Blue" is a popular alternative country song composed and originally performed by solo artist and former Whiskeytown band member Ryan Adams.
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `f5e3b9ca0bdb11eba7f7acde48001122`
  question: Who is the child of the performer of song Me And Bobby Mcgee?
  gold answer: Dean Miller
  prediction: "Me and Bobby McGee" is a song written by American singer-songwriter Kris Kristofferson and songwriter Fred Foster, originally performed by Roger Miller.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

- query_id: `265daf200bdc11eba7f7acde48001122`
  question: Where was the place of death of Maurice, Prince Of Orange's father?
  gold answer: Delft
  prediction: Before he became Prince of Orange upon the death of his eldest half-brother Philip William in 1618, he was known as Maurice of Nassau.
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `1c0dd3b00bdc11eba7f7acde48001122`
  question: Which country Aleksander Koniecpolski (1620–1659)'s father is from?
  gold answer: Polish-Lithuanian Commonwealth
  prediction: Prince Aleksander Koniecpolski (1620–1659) was a Polish nobleman.
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `bab3b6d00bda11eba7f7acde48001122`
  question: What is the date of death of the director of film Madame La Presidente?
  gold answer: 10 August 1960
  prediction: Madame la Presidente is a surviving 1916 silent film comedy produced by Oliver Morosco and directed by Frank Lloyd.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

## B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT

- query_id: `a80d84e7096d11ebbdb0ac1f6bf848b6`
  question: Which film was released first, Aas Ka Panchhi or Phoolwari?
  gold answer: Phoolwari
  prediction: Aas Ka Panchhi is a 1961 Hindi movie produced by J.
  answer chunk rank: 5
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Phoolwari( The Bower) is a 1946 Indian Bollywood film.

- query_id: `6718770a087311ebbd66ac1f6bf848b6`
  question: Which film whose director was born first, El Tonto or The Heart Of Doreon?
  gold answer: The Heart Of Doreon
  prediction: His first film as director was" Ranbhoomi" and last film as director was" Albela".
  answer chunk rank: 3
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: The Heart of Doreon( also known as In the Heart of Doreon and misspelled as The Heart of Dorean) is a 1921 American silent short Western romantic drama film produced by Cyrus J.

- query_id: `7f7046d308f711ebbdaaac1f6bf848b6`
  question: Who was born first out of Aivar Kuusmaa and Andy Summers?
  gold answer: Andy Summers
  prediction: Aivar Kuusmaa( born 12 June 1967) is an Estonian basketball coach and former professional basketball player who played mostly at the shooting guard position.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Andrew James Somers( born 31 December 1942 from Poulton- le- Fylde, Lancashire), known professionally as Andy Summers, is an English singer and guitarist who was a member of the rock band the Police.

- query_id: `914b452c0bdc11eba7f7acde48001122`
  question: What is the place of birth of the director of film Gaby: A True Story?
  gold answer: Mexico City
  prediction: Gaby: A True Story is a 1987 American- Mexican drama biographical film directed by Luis Mandoki, and starring Rachel Chagall( who, at the time, was billed under her real name, Rachel Levin), Norma Aleandro, Liv Ullmann, and Robert Loggia.
  answer chunk rank: 5
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Luis Mandoki (born August 17, 1954 in Mexico City) is a Mexican film director working in Mexico and Hollywood.

- query_id: `e311a3ba0bdc11eba7f7acde48001122`
  question: What is the place of birth of Lisbeth Palme's husband?
  gold answer: Stockholm
  prediction: It is not to be confused with the place of birth or place of residence, although two or all three of these locations may be identical depending on the person's circumstances.
  answer chunk rank: 2
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: " Sven Ulric" Adalvard Palme( born May 25, died- May 14, 1977) was a Swedish historian and professor at Stockholm University.

- query_id: `bdd526c4091811ebbdaeac1f6bf848b6`
  question: Which film came out first, 3 Dots or Dying God?
  gold answer: Dying God
  prediction: 3 Dots is a 2013 Malayalam comedy film directed by Sugeeth.
  answer chunk rank: 3
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Dying God( also known as Final Spawn) is a 2008 Argentinian – French horror- science fiction film directed by Fabrice Lambot.

- query_id: `435f65fa0baf11ebab90acde48001122`
  question: Who is the father-in-law of Sisowath Kossamak?
  gold answer: Norodom Sutharot
  prediction: He was also the father- in- law of Field Marshal Gen Sugiyama.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Suramarit was born in Phnom Penh to Prince Norodom Sutharot.

- query_id: `9aa8008408de11ebbd9eac1f6bf848b6`
  question: Which film has the director born later, Christ Walking On The Water or 45 Fathers?
  gold answer: 45 Fathers
  prediction: Christ Walking on the Water is an 1899 French short silent film directed by Georges Méliès.
  answer chunk rank: 3
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 45 Fathers is a 1937 American comedy film directed by James Tinling, written by Frances Hyland and Albert Ray, and starring Jane Withers, Thomas Beck, Louise Henry, Richard Carle, Nella Walker and Andrew Tombes.

- query_id: `434dea7708d211ebbd95ac1f6bf848b6`
  question: Who lived longer, Ludwig Elsbett or Pamela Ann Rymer?
  gold answer: Ludwig Elsbett
  prediction: Pamela Ann Rymer( January 16, 1941 – September 21, 2011) was a United States Circuit Judge of the United States Court of Appeals for the Ninth Circuit and a United States District Judge of the United States District Court for the Central District of California.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Ludwig Elsbett( born November 8, 1913 in Salz, Lower Franconia, Germany – d.

- query_id: `02b62fce087211ebbd64ac1f6bf848b6`
  question: Which film whose director is younger, Phalitamsha or Gladiators Seven?
  gold answer: Phalitamsha
  prediction: Gladiators Seven( also known as The Revolt of the Seven, The Spartan Gladiator and The Spartan Gladiators) is a 1964 Italian peplum film directed by Alberto De Martino and starring Tony Russel.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Released in 1976 Phalitamsha is a romantic Kannada movie, directed by S.

## G_CONTEXT_TOO_LONG_OR_ANSWER_LATE

- query_id: `83bf3b5a0bd911eba7f7acde48001122`
  question: When did Lothair Ii's mother die?
  gold answer: 20 March 851
  prediction: Waldrada was the mistress, and later the wife, of Lothair II of Lotharingia.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 20 March 851) was the daughter of Hugh of Tours, a member of the Etichonen family.

- query_id: `0bedb7e80bdc11eba7f7acde48001122`
  question: Why did John Middleton Murry's wife die?
  gold answer: tuberculosis
  prediction: John Middleton Murry Jr.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Mansfield was diagnosed with extrapulmonary tuberculosis in 1917; the disease claimed her life at the age of 34.

- query_id: `b7f5f7200bdd11eba7f7acde48001122`
  question: Which country the composer of film Thunder On The Hill is from?
  gold answer: Austrian
  prediction: Thunder on the Hill is a 1951 American film noir crime film directed by Douglas Sirk and starring Claudette Colbert and Ann Blyth with Robert Douglas, Gladys Cooper, Michael Pate, John Abbott and Norma Varden.
  answer chunk rank: 7
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Salter (January 14, 1896 in Lviv – July 23, 1994 in Studio City, Cal.) was an Austrian-American film composer.

- query_id: `076288460bde11eba7f7acde48001122`
  question: What is the date of birth of Henry I Of Ziębice's father?
  gold answer: 1322
  prediction: Henry I of Ziębice (– aft.
  answer chunk rank: 7
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Nicholas the Small (Mikołaj Mały) (1322/1327 – 23 April 1358) was a Duke of Ziębice from 1341 until his death.

- query_id: `96b7c1a60bdd11eba7f7acde48001122`
  question: Where was the place of death of Sancha Of Castile, Queen Of Navarre's mother?
  gold answer: Palencia
  prediction: She was the youngest daughter of Sancho VI of Navarre and Sancha of Castile, who died in 1179, about two years after Blanche's birth.
  answer chunk rank: 7
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Their children were: She died in Palencia, and was buried at the Cathedral of Santiago de Compostela.

- query_id: `fe2dd4b20bdb11eba7f7acde48001122`
  question: Who is the spouse of the director of film The Glass Boat?
  gold answer: Käthe von Nagy
  prediction: The Glass Boat (French: Le bateau de verre, German: Das brennende Schiff) is a 1927 French-German silent film directed by Constantin J.
  answer chunk rank: 7
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: He is also known for his marriage to the Hungarian actress, singer, and model Käthe von Nagy.

- query_id: `f20ae8a80bdd11eba7f7acde48001122`
  question: Where does Louisa Charlotte Tyndall's husband work at?
  gold answer: Royal Institution
  prediction: Louisa Charlotte Tyndall (nee Hamilton, 1845–1940) was the oldest daughter of Lord Claud Hamilton in England.
  answer chunk rank: 5
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: From 1853 to 1887 he was professor of physics at the Royal Institution of Great Britain in London.

- query_id: `b7d447220bda11eba7f7acde48001122`
  question: What is the date of death of Alexander Of Masovia's father?
  gold answer: 21 January 1426
  prediction: The date of Theodred's consecration unknown, but the date of his death was sometime between 995 and 997.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 1353/1356 – 21 January 1426) , was a Polish prince member of the House of Piast from the Masovian branch, from 1373/74 Duke of Rawa, and after the division of the paternal inheritance between him and his brother in 1381, ruler over Rawa, Płock, Sochaczew, Gostynin, Płońsk and Wizna, since 1386 hereditary Polish vassal, since 1388 ruler over Belz, during 1382–1401 he lost Wizna and during 1384–1399 and 1407–1411 he lost Zawkrze, during 1384–1399 he lost Płońsk, taken by the Teutonic Order.

- query_id: `8b5f752e0bdd11eba7f7acde48001122`
  question: Which award the director of film Edelweiss Pirates (Film) received?
  gold answer: Deutscher Filmpreis
  prediction: Edelweiss Pirates is a 2004 German film directed by Niko von Glasow.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: For his film No Place to Go he won the Deutscher Filmpreis.

- query_id: `74b1498a0bdb11eba7f7acde48001122`
  question: What nationality is the director of film Overland Adventure?
  gold answer: Australian
  prediction: Deepak Sareen is a Bollywood film director and assistant director.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Ian Barry is an Australian director of film and TV.

## H_TITLE_NEEDED_FOR_SUBJECT_RECOVERY

- query_id: `0d9251260baf11ebab90acde48001122`
  question: Who is the sibling-in-law of Jean Tangye?
  gold answer: Nigel Tangye
  prediction: He was the son -in- law of Jean- Baptiste Vuillaume, and had Pablo de Sarasate amongst his students.
  answer chunk rank: 3
  answer oracle succeeded: True
  title prior succeeded: True
  answer sentence: He had two older brothers Nigel Tangye who was also an author and Colin Tangye, a Lloyds Underwriter.

- query_id: `15d1892108ef11ebbda8ac1f6bf848b6`
  question: Who was born later, Vincenzo Lapuma or Sy Kattelson?
  gold answer: Sy Kattelson
  prediction: Augustus Barratt( 1873- 1947) was a Scottish- born, later American, songwriter and musician.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: True
  answer sentence: Seymour Kattelson (February 11, 1923 – November 24, 2018), better known as Sy Kattelson, was an American photographer whose earliest work documents working class New Yorkers during the years immediately following World War II.

- query_id: `b3b6e11708cb11ebbd92ac1f6bf848b6`
  question: Who is older, Georg Wenker or Ida Turay?
  gold answer: Georg Wenker
  prediction: Ida Turay( 28 September 1907 – 2 June 1997) was a Hungarian film actress.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: True
  answer sentence: Georg Wenker( January 25, 1852 – July 17, 1911) was a German linguist who began documenting German dialect geography during the late nineteenth century.

- query_id: `215d741f08e511ebbda4ac1f6bf848b6`
  question: Which film has the director died earlier, Ethnic Notions or Gordon Of Ghost City?
  gold answer: Gordon Of Ghost City
  prediction: Ethnic Notions is a 1987 documentary film directed by Marlon Riggs.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: True
  answer sentence: Gordon of Ghost City( 1933) is a Pre- Code Universal movie serial based on the novel" Oh, Promise Me!" by Peter B.

## K_NO_CLEAR_FAILURE_MODE

- query_id: `a1cdb240085811ebbd5bac1f6bf848b6`
  question: Which film has the director who is older, God'S Gift To Women or Aldri Annet Enn Bråk?
  gold answer: God'S Gift To Women
  prediction: The film was a remake of Edith Carlmar's 1954 film" Aldri annet enn bråk", and Axel's début as a film director.
  answer chunk rank: 1
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: God's Gift to Women is a 1931 American pre-Code romantic musical comedy film directed by Michael Curtiz, starring Frank Fay, Laura LaPlante, and Joan Blondell.

- query_id: `9fe6a6760baf11ebab90acde48001122`
  question: Who is Raghnall Mac Ruaidhrí's paternal grandfather?
  gold answer: Ailéan mac Ruaidhrí
  prediction: Raghnall's father, Ruaidhrí Mac Ruaidhrí, appears to have been slain in 1318, at a time when Raghnall may have been under age.
  answer chunk rank: 1
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: He was an illegitimate son of Ailéan mac Ruaidhrí, and is recorded to have participated in the kindred's military actions against supporters of both the English Crown and Scottish Crown.

- query_id: `dcbee4b608b011ebbd85ac1f6bf848b6`
  question: Which film has the director who died first, The Goose Woman or You Can No Longer Remain Silent?
  gold answer: You Can No Longer Remain Silent
  prediction: You Can No Longer Remain Silent( German: Du darfst nicht länger schweigen) is a 1955 West German romantic drama film directed by Robert A.
  answer chunk rank: 3
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: You Can No Longer Remain Silent( German: Du darfst nicht länger schweigen) is a 1955 West German romantic drama film directed by Robert A.

- query_id: `2d8f3ebe0bda11eba7f7acde48001122`
  question: Where was the director of film The Private Life Of Cinema born?
  gold answer: Montreal, Quebec
  prediction: The Private Life of Cinema is a 2011 documentary by Quebec film director and producer Denys Desjardins.
  answer chunk rank: 7
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Denys Desjardins (born 1966 in Montreal, Quebec), is a film director, screenwriter, cinematographer, editor and film historian for more than twenty years.

- query_id: `f34d188608cb11ebbd93ac1f6bf848b6`
  question: Which film has the director who was born later, Playing It Wild or I'Ll Be Going Now?
  gold answer: I'Ll Be Going Now
  prediction: Tolgo il disturbo, internationally released as I'll Be Going Now, is a 1990 Italian comedy- drama film directed by Dino Risi.
  answer chunk rank: 4
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: Tolgo il disturbo, internationally released as I'll Be Going Now, is a 1990 Italian comedy- drama film directed by Dino Risi.

- query_id: `3e3cd62a086211ebbd5dac1f6bf848b6`
  question: Who was born later, Gideon Johnson Pillow or Holm Jølsen?
  gold answer: Holm Jølsen
  prediction: Holm Jølsen was married to Pauline Lovise Holmsen (1836–1903).
  answer chunk rank: 0
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: Holm Jølsen was married to Pauline Lovise Holmsen (1836–1903).

- query_id: `01309e5008bd11ebbd89ac1f6bf848b6`
  question: Which film whose director is younger, Dangerously They Live or Salad By The Roots?
  gold answer: Salad By The Roots
  prediction: Dangerously They Live is a 1941 American World War II spy film directed by Robert Florey, and starring John Garfield, Nancy Coleman and Raymond Massey.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Salad by the Roots( literally"( Eating) dandelions by the roots" which is the French idiom for" Pushing up the daisies") is a Franco- Italian comedy directed by Georges Lautner and released in 1964, a year after his success with Les Tontons flingueurs, which was also set in the Parisian underworld.

- query_id: `b0ac0fc8087b11ebbd68ac1f6bf848b6`
  question: Which film has the director who was born later, Henry Goes Arizona or The Blue Collar Worker And The Hairdresser In A Whirl Of Sex And Politics?
  gold answer: The Blue Collar Worker And The Hairdresser In A Whirl Of Sex And Politics
  prediction: The Blue Collar Worker and the Hairdresser in a Whirl of Sex and Politics( also known as" The Worker and the Hairdresser") is a 1996 Italian comedy film directed by Lina Wertmüller.
  answer chunk rank: 0
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: The Blue Collar Worker and the Hairdresser in a Whirl of Sex and Politics( also known as" The Worker and the Hairdresser") is a 1996 Italian comedy film directed by Lina Wertmüller.

- query_id: `b64f541e088d11ebbd70ac1f6bf848b6`
  question: Which film has the director who was born later, Illusions (1982 Film) or It'S A Wonderful Afterlife?
  gold answer: It'S A Wonderful Afterlife
  prediction: It's a Wonderful Afterlife is a 2010 British comedy film directed by Gurinder Chadha.
  answer chunk rank: 3
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: It's a Wonderful Afterlife is a 2010 British comedy film directed by Gurinder Chadha.

- query_id: `0dc9691b087911ebbd67ac1f6bf848b6`
  question: Which film has the director born later, Arrête Ton Cinéma or Agni (2004 Film)?
  gold answer: Arrête Ton Cinéma
  prediction: Arrête ton cinéma is a 2016 French comedy film directed by Diane Kurys.
  answer chunk rank: 0
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: Arrête ton cinéma is a 2016 French comedy film directed by Diane Kurys.
