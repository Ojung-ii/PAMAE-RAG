# B2 Context-Use Failure Examples

## A_ANSWER_NOT_IN_CONTEXT

- query_id: `5abe953b5542993f32c2a170`
  question: what is one of the stars of  The Newcomers known for
  gold answer: superhero roles as the Marvel Comics
  prediction: Best known for her portrayal of ingénues, Dee earned a Golden Globe Award as one of the year's most promising newcomers for her performance in Robert Wise's "Until They Sail" (1958).
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

- query_id: `5abc030e554299642a094bdc`
  question: The Distribution of Industry act was passed by a man who was prime minister when? 
  gold answer: 1945 to 1951
  prediction: Also, the Deputy Prime Minister of Canada does not act as a "number two".
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `5ab57fc4554299488d4d99c0`
  question: In which county is the town in which Raymond Robertsen was born ?
  gold answer: Finnmark county,
  prediction: Raymond is a town in the County of Warner No.
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `5adcd4325542994d58a2f6ed`
  question: Are Colocasia and Coronilla both flowering plants?
  gold answer: yes
  prediction: Colocasia is a genus of flowering plants in the family Araceae, native to southeastern Asia and the Indian subcontinent.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

- query_id: `5a8481945542997175ce1ed3`
  question: Are Steve Perry and Leslie West both singers?
  gold answer: yes
  prediction: John, Billy Gibbons from ZZ Top, Joe Perry from Aerosmith, Leslie West from Mountain, and Brian Setzer from the Stray Cats.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

- query_id: `5a7a3a945542996a35c17147`
  question: One Raffles Place is one of the tallest skyscrapers in the city of Singapore and tallest in the wolrd outside North America until it was succeeded by a Building in city?
  gold answer: Hong Kong
  prediction: At 280 m , it was also the tallest building in the world outside North America at the time of its completion in 1986, surpassing South Korea's 63 Building completed one year earlier, until it was succeeded by the Bank of China Tower.
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `5ae40d405542996836b02c28`
  question: At what intersection was the former home of the wooden roller coaster now located at Six Flags Great America in Gurnee, Illinois located?
  gold answer: North Avenue and First Avenue
  prediction: Little Dipper is a wooden roller coaster located at Six Flags Great America in Gurnee, Illinois.
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `5ab29c24554299449642c932`
  question: Are Giuseppe Verdi and Ambroise Thomas both Opera composers ?
  gold answer: yes
  prediction: Giuseppe Fortunino Francesco Verdi (] ; 9 or 10 October 1813 – 27 January 1901) was an Italian opera composer.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

- query_id: `5a83411655429966c78a6b5d`
  question: Who created the NBC sitcom that Johnny Pemberton appears in as the character Bo Thompson?
  gold answer: Justin Spitzer
  prediction: He is best known for his role as the titular "Son of Zorn" in the short-lived Fox sitcom, and has also appeared as the recurring character Bo Thompson in the NBC sitcom "Superstore".
  answer chunk rank: None
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: 

- query_id: `5a717d4c5542994082a3e854`
  question: Who has written more than 300 papers, Semyon Aranovich Gershgorin or Pavel Alexandrov?
  gold answer: Pavel Sergeyevich Alexandrov
  prediction: It was introduced by Pavel Alexandrov.
  answer chunk rank: None
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: 

## B_ANSWER_IN_CONTEXT_WRONG_ENTITY_OUTPUT

- query_id: `5ab69f9a554299710c8d1ef8`
  question: The fictional private detective that appears in "The Adventure of the Seven Clocks" what written by whom?
  gold answer: Sir Arthur Conan Doyle
  prediction: Pepe Carvalho is a fictional private detective, the protagonist of a series of novels written by Manuel Vázquez Montalbán.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Sherlock Holmes ( ) is a fictional private detective created by British author Sir Arthur Conan Doyle.

- query_id: `5ade9c9c5542997c77adee8c`
  question: What screenplay was worked on by both Edward Carfagno and Miklos Rozsa?
  gold answer: Julius Caesar
  prediction: Several pieces of music by the original composer Miklos Rozsa were also utilised.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Edward Carfagno (November 28, 1907 – December 28, 1996) was an art director who established himself in the 1950s with his Oscar-winning work on such films as Vincente Minnelli's "The Bad and the Beautiful" (1952), Joseph Mankiewicz's "Julius Caesar" (1953) and William Wyler's "Ben-Hur" (1959).

- query_id: `5a85c3225542992a431d1b95`
  question: The 2000 ICC KnockOut Trophy was the debut of a Jamaican cricketer who is a right-handed what?
  gold answer: middle order batsman
  prediction: The 2000 ICC KnockOut Trophy was a One Day International cricket tournament held in Kenya (which helped to booster cricket in Kenya).
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: He is a right-handed middle order batsman and an off-spinner.

- query_id: `5ab3cecd5542992ade7c6eae`
  question: How do the Peter Laufer books Forbidden Creatures and No Animals Were Harmed differ in their focus on animals?
  gold answer: his own opinions changed
  prediction: No Animals Were Harmed: The Controversial Line Between Entertainment and Abuse is a 2011 book by Peter Laufer.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Meanwhile, the author recounts how his own opinions changed about that line when he talks to the different people about their beliefs.

- query_id: `5a714dea5542994082a3e7a9`
  question: Which 2009 animated film is from Japan, Summer Wars or The Secret of Kells?
  gold answer: Summer Wars
  prediction: The Secret of Kells is a 2009 French-Belgian-Irish animated fantasy film animated by Cartoon Saloon that premiered on 8 February 2009 at the 59th Berlin International Film Festival.
  answer chunk rank: 1
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: At the Mainichi Film Awards, "Summer Wars" won the Animation Film Award and "Denshin-Bashira Elemi no Koi" won the Ōfuji Noburō Award.

- query_id: `5a84574455429933447460e6`
  question: In what year was the Golden State NBA player, who was part of the Cavaliers-Warriors rivalry, named NBA Finals Most Valuable Player?
  gold answer: 2015
  prediction: Golden State's Andre Iguodala was named the Finals Most Valuable Player (MVP).
  answer chunk rank: 1
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Iguodala won an NBA championship with the Warriors in 2015, when he was named the NBA Finals Most Valuable Player.

- query_id: `5ab8829d55429934fafe6e08`
  question: The View from the Bottom is the fifth studio album by an American rock band best known for what hit song?
  gold answer: My Own Worst Enemy
  prediction: The View from the Bottom is the fifth studio album by the American rock band Lit, released on June 19, 2012 through Megaforce Records.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: They are best known for their hit song "My Own Worst Enemy".

- query_id: `5a7b1c0a55429931da12c9c9`
  question: This Experts Network sports analysts was inducted into the Pro Football Hall of Fame in 2000 and played in the NFL for how many seasons?
  gold answer: 13 seasons
  prediction: He was inducted into the Pro Football Hall of Fame in 2000.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: He played in the NFL for 13 seasons and spent the entirety of his career with the Raiders franchise.

- query_id: `5a7542425542996c70cfaecc`
  question: Who was born first, Karen Joy Fowler or Bruce Chatwin?
  gold answer: Bruce Chatwin
  prediction: Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Charles Bruce Chatwin (13 May 194018 January 1989) was an English travel writer, novelist, and journalist.

- query_id: `5adecc7755429975fa854f9d`
  question: What WikiLeaks using whistleblower is notable for having a hacking organization with a user base of over 1,800,000?
  gold answer: Jeremy Hammond
  prediction: The organization has a user base of over 1,800,000.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: HackThisSite.org, commonly referred to as HTS, is an online hacking and security website founded by Jeremy Hammond, with the site being maintained by a members of the community after his departure.

## G_CONTEXT_TOO_LONG_OR_ANSWER_LATE

- query_id: `5a8835dc5542994846c1ce2b`
  question: Who is a winner of the 2013 6 Hours of Silverstone a co-commentator for?
  gold answer: BBC Formula One
  prediction: The 2013 6 Hours of Silverstone was an auto racing event held at the Silverstone Circuit, near Silverstone, England on 12–14 April 2013.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: He has also been a co-commentator and pundit for BBC Formula One coverage on TV, radio and online.

- query_id: `5a8f5b6f554299458435d5e7`
  question: Sand Mountainis part of the southern tip of a mountain chain in which part of North America ?
  gold answer: eastern North America
  prediction: It is part of the southern tip of the Appalachian mountain chain and it is the largest plateau in the chain.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: The Appalachian Mountains ( , French: "les Appalaches" ), often called the Appalachians, are a system of mountains in eastern North America.

- query_id: `5a7732dc55429972597f149b`
  question: What 1944 Bollywood film was the mother of Bollywood actor Govinda in?
  gold answer: Geet or The Song
  prediction: She is the mother of Bollywood actor Govinda.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Geet or The Song is a 1944 Bollywood film.

- query_id: `5a86b13f55429960ec39b6c3`
  question: Where was the second World Junior Ice Hockey Championship in which Miroslav Přerost coached the men's national junior ice hockey team hosted?
  gold answer: Ufa, Russia
  prediction: He coached the men's national junior ice hockey team at the 2012, 2013 and the 2014 World Junior Ice Hockey Championships.
  answer chunk rank: 7
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: It was hosted in Ufa, Russia.

- query_id: `5ae7535c5542997b22f6a6d8`
  question: The 53rd National Hockey League All-Star Game took place at the indoor arena that was completed in what year?
  gold answer: 1998
  prediction: The 47th National Hockey League All-Star Game took place on January 18, 1997, at the San Jose Arena, home of the San Jose Sharks.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: It was completed in 1998, at a cost of US$185 million, almost entirely publicly financed, and features 70 suites and 2,623 club seats.

- query_id: `5adcdf455542994ed6169c11`
  question: What where both Hawker Hurricane and No. 1455 Flight apart of?
  gold answer: Royal Air Force
  prediction: The flight, strength of which had been reduced to three Hawker Hurricane Mk.IIs by this time, was disbanded on 30 May 1946 at RAF Kallang, Malaya, as No.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: The Hawker Hurricane is a British single-seat fighter aircraft of the 1930s–1940s that was designed and predominantly built by Hawker Aircraft Ltd for the Royal Air Force (RAF).

- query_id: `5ab874ba5542990e739ec904`
  question: The Twelfth United States Army Group commander was the first chairman of what?
  gold answer: Joint Chiefs of Staff
  prediction: The Twelfth United States Army Group was the largest and most powerful United States Army formation ever to take to the field.
  answer chunk rank: 6
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Bradley was the first Chairman of the Joint Chiefs of Staff and oversaw the U.S.

- query_id: `5a85eed75542996432c5713b`
  question: Where did the descendants of the group of black Indians associated with the Seminole people settle?
  gold answer: Coahuila, Mexico
  prediction: The Black Seminoles are black Indians associated with the Seminole people in Florida and Oklahoma.
  answer chunk rank: 5
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: The Mascogos (also known as "negros mascagos") are an afrodescendant group in Coahuila, Mexico.

- query_id: `5ae600325542992663a4f237`
  question: What type of diary did one of the founders of the John Bishop Memorial Hospital in Srinagar write?
  gold answer: a travel diary
  prediction: With Fanny Jane Butler she founded the John Bishop Memorial hospital in Srinagar.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Unbeaten Tracks in Japan (日本奥地紀行 , Nihon Okuchi Kikō ) is a travel diary written by Isabella Bird of her trip to Japan in 1878, at the age of 47.

- query_id: `5a8fb0be5542997ba9cb32ed`
  question: What was the previous name of the hotel Bill Cosby recorded his comedy album, For Adults Only, in?
  gold answer: the Las Vegas Hilton
  prediction: For Adults Only (1971) is the 13th comedy album by Bill Cosby.
  answer chunk rank: 7
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: It opened in 1969 as the International Hotel, and was known for many years as the Las Vegas Hilton, then briefly as the LVH – Las Vegas Hotel and Casino.

## H_TITLE_NEEDED_FOR_SUBJECT_RECOVERY

- query_id: `5a758ce05542992db947367c`
  question: Who is younger Jenny Bae or Lionel Richie ?
  gold answer: Jenny Bae
  prediction: Lionel Brockman Richie Jr.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: True
  answer sentence: Jenny Bae (; born 1980) is a South Korean crossover violinist.

- query_id: `5a72bd0b5542992359bc318f`
  question: Who achieved more academically, Andrea Martin or Mark Hoplamazian? 
  gold answer: Mark S. Hoplamazian
  prediction: The ceremony was hosted by Andrea Martin and Martin Short at the Harbour Castle Hilton Hotel.
  answer chunk rank: 5
  answer oracle succeeded: True
  title prior succeeded: True
  answer sentence: 

## K_NO_CLEAR_FAILURE_MODE

- query_id: `5ae6c2285542995703ce8b9a`
  question: Sparking the Marian civil war, who helped the recently abdicated queen to escape her imprisonment?
  gold answer: the Queen's gaoler
  prediction: The Marian civil war in Scotland (1568–1573) was a period of conflict which followed the abdication of Mary, Queen of Scots, and her escape from Loch Leven Castle in May 1568.
  answer chunk rank: 5
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: In 1588, the Queen's gaoler inherited the title Earl of Morton, and moved away from the castle.

- query_id: `5a749af055429979e28829b7`
  question: Which Walt Disney film was produced first, The Apple Dumpling Gang or Something Wicked This Way Comes?
  gold answer: The Apple Dumpling Gang
  prediction: The Apple Dumpling Gang Rides Again is a 1979 American comedy-western film produced by Walt Disney Productions and a sequel to "The Apple Dumpling Gang" (1975), starring the comedy duo of Tim Conway and Don Knotts reprising their respective roles as Amos and Theodore.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: The Apple Dumpling Gang Rides Again is a 1979 American comedy-western film produced by Walt Disney Productions and a sequel to "The Apple Dumpling Gang" (1975), starring the comedy duo of Tim Conway and Don Knotts reprising their respective roles as Amos and Theodore.

- query_id: `5ae1389655429901ffe4ae05`
  question: Bethpage State Parkway begins with an interchange at which Long Island-based limited access highway?
  gold answer: Southern State Parkway
  prediction: The Southern State Parkway (also known as the Southern State or Southern Parkway) is a 25.53 mi limited-access highway on Long Island, New York, in the United States.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: It begins at a trumpet interchange with the Southern State Parkway in the village of North Massapequa and serves Boundary Avenue, NY 24, and Central Avenue before terminating at a traffic circle with Plainview Road and a local park road in Bethpage State Park.

- query_id: `5ab94bc2554299743d22eacf`
  question: Bytham Castle is a castle in the civil parish of how many houses?
  gold answer: 300
  prediction: Castle Bytham is a village and civil parish of around 300 houses in South Kesteven, Lincolnshire, England.
  answer chunk rank: 3
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: Castle Bytham is a village and civil parish of around 300 houses in South Kesteven, Lincolnshire, England.

- query_id: `5ae1f17e554299234fd04349`
  question: Which is located in Cornwall, Southwell Minster or Truro Cathedral?
  gold answer: The Cathedral of the Blessed Virgin Mary, Truro
  prediction: Southwell Minster or is a minster and cathedral, in Southwell, Nottinghamshire, England.
  answer chunk rank: 4
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: The Cathedral of the Blessed Virgin Mary, Truro is a Church of England cathedral in the city of Truro, Cornwall.

- query_id: `5a72b2dc5542992359bc3173`
  question: What is the name of the actor who wrote the memoir Without you: A memoir of love, loss, and the Musical Rent and also stared as Mark Cohen in the Broadway production of "Rent"?
  gold answer: Anthony Rapp
  prediction: Without You: A Memoir of Love, Loss, and the Musical Rent is a 2006 memoir by a musical theater actor, Anthony Rapp.
  answer chunk rank: 0
  answer oracle succeeded: False
  title prior succeeded: False
  answer sentence: Without You: A Memoir of Love, Loss, and the Musical Rent is a 2006 memoir by a musical theater actor, Anthony Rapp.

- query_id: `5ade86b255429939a52fe8e0`
  question: Where is the ice hockey team based that Zdeno Chára currently serving as captain of?
  gold answer: Boston, Massachusetts
  prediction: Zdeno Chára (] ; born 18 March 1977) is a Slovak professional ice hockey defenseman, currently serving as captain of the Boston Bruins of the National Hockey League (NHL).
  answer chunk rank: 5
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: The Boston Bruins are a professional ice hockey team based in Boston, Massachusetts.

- query_id: `5a72334755429971e9dc934c`
  question: "Heartbreak Hurricane" was recorded by which country artist, that also goes by the name Ricky Skaggs?
  gold answer: Rickie Lee Skaggs
  prediction: "Heartbreak Hurricane" is a song written by Larry Cordle and Jim Rushing, and recorded by American country music artist Ricky Skaggs.
  answer chunk rank: 1
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Rickie Lee Skaggs (born July 18, 1954), known professionally as Ricky Skaggs, is an American country and bluegrass singer, musician, producer, and composer.

- query_id: `5ae40b2b55429970de88d8b3`
  question: In between  Polytechnic University of the Philippines and California Polytechnic State University which was founded as a vocational high school?
  gold answer: California Polytechnic State University
  prediction: Founded in 1901 as a vocational high school, it is currently one of only two polytechnic universities in the 23-member California State University system.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: California Polytechnic State University, also known as California Polytechnic State University, San Luis Obispo, Cal Poly San Luis Obispo, or Cal Poly, is a public university located in San Luis Obispo, California, United States.

- query_id: `5ae26fad554299495565da6f`
  question: Which historical drama filmed in the Winter Palace of the Russian State Hermitage Museum stars Sergey Dreyden?
  gold answer: Russian Ark
  prediction: It was filmed entirely in the Winter Palace of the Russian State Hermitage Museum using a single 96-minute Steadicam sequence shot.
  answer chunk rank: 0
  answer oracle succeeded: True
  title prior succeeded: False
  answer sentence: Russian Ark (Russian: Русский ковчег , "Russkij Kovcheg") is a 2002 historical drama film directed by Alexander Sokurov.
