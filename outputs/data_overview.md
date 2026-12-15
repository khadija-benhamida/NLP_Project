# DialogSum overview (read these by hand)

- train: 12460 rows, 12460 dialogues, refs per dialogue [1]
- validation: 500 rows, 500 dialogues, refs per dialogue [1]
- test: 1500 rows, 500 dialogues, refs per dialogue [3]

## 10 random train dialogues

### train_10476  (topic: take a taxi)
```
#Person1#: Excuse me, but I think you've made a wrong turn. You were supposed to turn left on Wilson Boulevard.
#Person2#: Oh, I am sorry. Didn't you say 1323 Wilson?
#Person1#: No, 3023. It is OK though. You don't have to take me there. I can walk from here.
#Person2#: Why don't I just make a U-turn there? It's a one-way street; see the sign up ahead. Maybe if I turn left here, I can come down the next street.
#Person1#: We can't do that during rush hour really, though it won't be much trouble. Sometimes one can wait 30 minutes for a taxi, so I'm happy to get this close.
#Person2#: 30 minutes! I've been riding around all day looking for passengers.
```
**Reference:** #Person2# drives the wrong way, so #Person1# wants to walk from here. Though #Person2# suggests making a U-turn, #Person1# refuses because of the heavy traffic.

### train_1824  (topic: business talk)
```
#Person1#: I have here our price sheet on a F. O. B. basis. The prices are given without engagement.
#Person2#: Good, if you ' ll excuse me, I ' ll go over the sheet right now.
#Person1#: Take your time.
#Person2#: I can tell you at a glance that your prices are much too high.
#Person1#: I ' m surprised to hear you say so. You know that the cost of pro - duction has been skyrocketing in recent years.
#Person2#: We only ask that your prices be comparable to others. That ' s reasonable, isn ' t it?
#Person1#: Well, to get the business done, we can consider making some concessions in our price. But first, you ' ll have to give me an idea of the quantity you wish to order from us, so that we may adjust our prices accordingly.
#Person2#: The size of our order depends greatly on the prices. Let ' s settle that matter first.
#Person1#: Well, as I ' Ve said, if your order is large enough, we ' re ready to reduce our prices by 2 percent.
#Person2#: When I say your prices are much too high, I don ' t mean they are higher merely by 2 or 3 percent.
#Person1#: How much do you mean then? Can you give me a rough idea?
#Person2#: To have this business concluded, I should say a reduction of least 10 percent would help.
#Person1#: Impossible. How can you expect us to make a reduction to that extent?
#Person2#: I think you are as well - informed as I am about the market for chemical fertilizers. It ' s unnecessary for me to point out that sup - ply exceeds demand at present and that this situation is apt to continue for a long time yet. May I suggest that you call your home office and see what they have to say?
#Person1#: Very well, I will.
```
**Reference:** #Person2# thinks the prices provided by #Person1# are much too high, and #Person1# considers making some concessions in their price. #Person1# offers to reduce the prices by 2 percent, but #Person2# wants a reduction of at least 10 percent. #Person1# isn't willing to compromise, so #Person2# suggests #Person1# call their home office. #Person1# agrees.

### train_409  (topic: hobbies)
```
#Person1#: Well, my particular interest is collecting stamps, especially the rare ones. What about you?
#Person2#: I'm afraid that's not my cup of tea. I just find skin-diving attracting.
#Person1#: So have you ever been to the stamp display of the town?
```
**Reference:** #Person1# likes collecting stamps, and #Person2# likes skin-driving.

### train_12149  (topic: job interview)
```
#Person1#: You are still a student?
#Person2#: Yes, but I will graduate from the Shanghai Finance and Trade school next month.
#Person1#: Are you sure you can be a successful cashier?
#Person2#: I'm sure. You know my major is statistics and I get excellent records in all of the courses I have taken.
#Person1#: That's only for your theory foundation. I am afraid if you have ever handled large amounts of cash before?
#Person2#: Yes, my father runs a business so I have opportunity to work in the finance department every holiday.
#Person1#: Good. I think you'll make a good cashier.
#Person2#: Thank you.
```
**Reference:** #Person2# tells #Person1# #Person2#'s obtained excellent records as well as practical experience. #Person1# thinks #Person2# will be a successful cashier.

### train_4506  (topic: choosing gifts)
```
#Person1#: Sally, I have no idea what to buy for Linda's birthday.
#Person2#: Me, neither. Would you like to go shopping with me this afternoon, Mike?
#Person1#: Yes, I'd love to and I can choose a gift for her.
#Person2#: We need to think about what she might like. What are her hobbies?
#Person1#: She likes listening to music, reading books and playing tennis.
#Person2#: Then we can get her some CDs or books. Tennis rackets or tennis shoes are OK, too.
#Person1#: OK. Let's go to the bookstore first and then the department store.
#Person2#: No problem.
```
**Reference:** Mike and Sally will go shopping together to choose some gifts for Linda. They talk about Linda's preference.

### train_4012  (topic: new gym)
```
#Person1#: Have you been to the new gym? It's really nice.
#Person2#: I was going to ask you the same thing. I was over there yesterday afternoon. It was very impressive.
#Person1#: That equipment in the weight room is worth a pretty penny, I'd say.
#Person2#: You're telling me. I used to belong to a commercial fitness facility and they didn't have stations half that price.
#Person1#: I was really upset about those fee increases last year, I see the facilities, I have to admit that the money was well spent.
#Person2#: I agree.
#Person1#: Oh, there is a fully equipped acrobatics room.
#Person2#: Oh, it's so fun. I didn't even see that when I came in.
#Person1#: I saw all kinds of things that I wouldn't know how to use.
#Person2#: Hey! I could show you some basic techniques if you'd like.
#Person1#: Wow, that would be great. I wonder if we need to sign up for a class first.
#Person2#: Great! I can't wait to get back into shape!
```
**Reference:** Both #Person1# and #Person2# are impressed by the new gym and the equipment, so they decide to sign up for a class first.

### train_3657  (topic: a leaky pipe)
```
#Person1#: Thank you for coming.
#Person2#: You're welcome. What's the problem?
#Person1#: I have a leaky pipe.
#Person2#: Where exactly is the pipe?
#Person1#: The pipe is behind a wall in my bathroom.
#Person2#: How long has the pipe been leaking?
#Person1#: It began leaking a couple of days ago.
#Person2#: I must tell you that in order to get to the pipe, I must tear down that wall.
#Person1#: I know.
#Person2#: That won't be a problem?
#Person1#: Not as long as it gets fixed.
#Person2#: All right, I will start working now.
```
**Reference:** #Person2# comes to fix #Person1#'s leaky pipe. #Person1# doesn't mind if the wall needs tearing down.

### train_2286  (topic: movie discussion)
```
#Person1#: What an amazing film! I can't remember the last time I felt this good coming out of a movie theater!
#Person2#: I know what you mean. Robert Redford is my favorite actor, so I knew I would like it.
#Person1#: Yeah, but there were so many little things that were cool - the music, the lighting, the way the camera kept moving around... I don't think I've ever seen a more interesting film.
#Person2#: It definitely got me thinking. Also, there was one pan in the middle that was pretty sad...
#Person1#: Oh, don't remind me! I cried that whole time!
#Person2#: Come on. Let's get some coffee and pie and keep talking!
#Person1#: Great idea!
```
**Reference:** #Person1# and #Person2# discuss a movie they just finished. Both of them think it's amazing and interesting.

### train_12066  (topic: Casual talk)
```
#Person1#: How are you, Kim? I haven't seen you around for a few days. 
#Person2#: Oh, I was out sick most of last week. I'm still not completely over it. You'd better not get too close! 
#Person1#: I'm sorry to hear about that. Why don't you join me for a hot cup of tea? It'll be good for you! 
#Person2#: Sure, why not? I could use a rest. 
```
**Reference:** #Person1# invites Kim to have a cup of tea.

### train_1679  (topic: negotiation with price)
```
#Person1#: I've come to hear about your offer.
#Person2#: We have the offer ready for you. Let me check. 10 boxes with 50 brooches per box, at 20, 000 yuan ; 20 boxes with 50 waistbands per box, at 30, 000 yuan ; 15 boxes with other ornaments per box, at 7, 500 yuan, for shipment in June. The offer is valid for five days.
#Person1#: I can tell you right now that your prices are a little higher than we expected.
#Person2#: You know that the prices of the ornaments have been rising in recent years. The prices we offer this time compare favorably with quotations you can get else where.
#Person1#: I am afraid I can't agree with you there. I must point out your prices are higher than the quotations we've received from other companies.
#Person2#: But you must take the design and quality into consideration. You know we are superior to others in design and quality. We have various styles, which the other companies cannot catch up with.
#Person1#: I agree that yours are of the top.
#Person2#: Well, since your order is large enough, can you give me a rough idea?
#Person1#: To have this business concluded, I should say a reduction of least 10 % would help.
#Person2#: Impossible. How about 5 % off?
#Person1#: Right. A reduction of 5 % is acceptable.
```
**Reference:** #Person2# gives #Person1# an offer of ornaments. #Person1# thinks the price is higher than other companies. #Person2# asks #Person1# to consider design and quality. They agree on a 5% reduction.


## 5 test dialogues with their 3 references

### test_346  (topics: ['practice', 'future plan', 'job training'])
```
#Person1#: Well, you must be happy, Nathan you're almost ready to go to Chicago for your practice. We're sure going to miss you around here.
#Person2#: I'll miss you too, mom. But yeah, I'm excited about my summer. And don't be too sad. I'll be back in a few months, in time for the first day of school. By winter break, you'll hardly remember I was even gone.
#Person1#: So how do you think you'll do in the big city? Are you worried about working for a big newspaper like the Chicago Tribune?
#Person2#: Not really. I'm not afraid of hard work and I know how to organize my day. I think I'll do a good job.
#Person1#: But doing for practice isn't just for the company to profit, is it? It's also for you to get experience. Do you even know what you'll be doing?
#Person2#: I'm not worried about that. I've got a lot of natural curiosity. And I'm very social, I'm sure I'll learn from all the other people there.
#Person1#: What if they stick you in some backroom by yourself just copying papers or taking out the trash?
#Person2#: I don't think that will happen. They asked for someone who was good at editing, organizing computer files and keeping track of deadlines. And I already know who I'll be working with, one of their regular writers.
#Person1#: That's good, so you will probably get some on the job training. This is such a great opportunity for you.
```
- **Ref 1:** Nathan is going to Chicago for his practice in Chicago Tribune. His mother is worried about him and keeps asking him questions about this internship. Nathan says he'll work with a regular writer to get experience and she's finally at ease.
- **Ref 2:** Nathan's mum asks him about his coming internship in Chicago and feels worried about him, but Nathan is confident and positive. Nathan comforts her that he would be fine.
- **Ref 3:** Nathan is going to Chicago for practice and he is confident that he will do a good job and learn from others. Though worried at first, his mom thinks it's a great opportunity for him.

### test_379  (topics: ['young mother', 'single mother', 'An interview'])
```
#Person1#: Vet, can you tell us what you usually do to deal with stress and depression?
#Person2#: I eat a cucumber and go to bed. I figure it's a healthy alternative to chocolate.
#Person1#: Do you ever feel that having a baby has stopped you from your goals or dreams?
#Person2#: I always wanted to be a cheerleader, and that won't happen, I also miss out on a lot of freedom. No one makes me come home on time, and I probably wouldn't normally, but I now have a responsibility to my baby.
#Person1#: What is your favorite part of having a daughter?
#Person2#: It is so hard to narrow it down to one thing. I love the way she looks at me and admires me. She lets me feel so much love. She is innocent and pure. The best part of being with her is watching her go through every stage knowing there is somebody who loves her.
#Person1#: What are your plans for the future?
#Person2#: I am going to be a lawyer. Down the road, I hope to move out of Utah.
#Person1#: What are some of your future goals and dreams?
#Person2#: I want to start small. First and foremost, I am looking forward to graduating from high school. I eventually want to get married. Having a father figure in my baby's life is important to me because I missed out on that. I want to start modeling again, and I hope to keep up with my dancing and singing. It is also important to keep family traditions for me and my baby.
#Person1#: What is your favorite quote?
#Person2#: What happens in the dark will come out in the light. There is nothing that you can try to hide without it coming out sometime. It is important not to hide anything from yourself or anybody else.
#Person1#: What advice would you give teens?
#Person2#: Take things slow, and be a kid as long as you possibly can. Don't expect everything to be perfect, and make decisions for yourself. Live life to the fullest. Love yourself first, and everything else will fall into place.
```
- **Ref 1:** #Person1# interviews Vet, a high school girl who has become a mother. She shows her love to her daughter and talks about her future plans and gives advice to teens.
- **Ref 2:** Vet tells her own experience as a young mother and how her daughter changes her. Then she tells #Person1# her future goals and dreams. And she also gives teens advice.
- **Ref 3:** #Person1# is interviewing Vet and asking her about the ways she deals with stress as a young mother, feelings of having a baby, plans for the future, her favorite quote, and advice for teens.

### test_456  (topics: ['discussion on lanterns', 'Lantern Festival appreciation', 'Lantern Festival'])
```
#Person1#: Wow, there are so many lanterns to appreciate. Now, I can see why it's called the Lantern Festival. It deserves its name.
#Person2#: Yeah. People always enjoy the lighted lanterns and the gala performances.
#Person1#: What are they doing over there? People keep on gathering there.
#Person2#: Did you notice the characters on the lanterns?
#Person1#: Sure. But you know that I can't read any Chinese characters. What do they say?
#Person2#: They are puzzles. It's a tradition to solve the puzzles on the lanterns during the Lantern Festival.
#Person1#: Very interesting. But I'm afraid we'd better do something else. Hey, look! There is a huge lantern there. Let's get close to it.
#Person2#: It's really eye-catching. It's the biggest dragon lantern I've ever seen in all my life.
#Person1#: Really? Then I'm really lucky. Oh, it's spewing fireworks from its huge mouth.
#Person2#: Very impressive. It's made of glass which makes it even brighter.
#Person1#: There are many Chinese characters on its body, too. What are they about? Puzzles?
#Person2#: Let me have a look. Oh, no. They are Chinese poems which describe this happy scene.
```
- **Ref 1:** #Person1# and #Person2# are appreciating lanterns. #Person2# explains the customs of the Lantern Festival and Chinese characters on the lanterns to #Person1#.
- **Ref 2:** #Person1# and #Person2# participate in the Lantern Festival appreciation performance and enjoy the activities.
- **Ref 3:** #Person1# and #Person2# are appreciating lanterns. #Person1# asks about the Lantern Festival and #Person2# talks about the custom and puzzles on lanterns.

### test_279  (topics: ['food ordering', 'in a restaurant', 'food ordering'])
```
#Person1#: Excuse me, sir. What would you like to eat, Chinese food or western food?
#Person2#: I'd like to have Chinese food.
#Person1#: Are you going to have this set course or have dinner in the dining room?
#Person2#: Right here, please.
#Person1#: Please put down the table in front of you. It's more comfortable that way.
#Person2#: Oh, thank you. So nice you are.
#Person1#: It's my pleasure. What would you like to drink, milk, tea, coffee, orange juice or iced water?
#Person2#: I want a cup of bean milk. Do you have any?
#Person1#: Yes, here you are. Enjoy your meal.
#Person2#: Thanks a lot. Oh, excuse me. Can I take two value meals? And I want some chili paste.
#Person1#: OK, enjoy yourself, sir.
#Person2#: Oh, sorry to bother you. I want to know what kind of meat it is.
#Person1#: It is beef. Do you like it?
#Person2#: That's OK. Thanks very much.
#Person1#: You are welcome. Please press that button if you need any help.
#Person2#: OK.
```
- **Ref 1:** #Person2# orders Chinese food and asks for two value meals.
- **Ref 2:** #Person2# takes orders of Chinese food. #Person2# is pleased with #Person1#'s service.
- **Ref 3:** #Person2# orders some Chinese food with the help of #Person1#.

### test_44  (topics: ['buying a house', 'buying a house', 'buy a house'])
```
#Person1#: Have you ever thought of moving, Sarah?
#Person2#: We thought about it, but my husband and I can't afford it right now.
#Person1#: Buying a house near our company can be expensive, but there are ways to find cheaper houses.
#Person2#: Like what?
#Person1#: Well, you can buy a house far away from the city center. You would definitely save money that way.
#Person2#: That's a good idea.
#Person1#: My sister in law and her husband just bought a house that way. And they're pretty satisfied with it.
#Person2#: Is the house in poor condition?
#Person1#: Not at all, the woman who owned it bought it from her friend and took good care of it. But when she died she had no family left and no will, so the government had to sell it for her.
#Person2#: Was it a very old house?
#Person1#: Yes, it was about 50 years old. There were a few repairs that needed doing but it didn't take a lot of money or time.
#Person2#: Is it in a good location?
#Person1#: The area can be a bit rough in the evening but the neighbors watch out for each other so it's OK.
```
- **Ref 1:** Sarah is considering moving. #Person1# gives her advice on buying a house.
- **Ref 2:** Sarah wants to move. #Person1# suggests buying a cheaper house and offers information on possible options.
- **Ref 3:** Sarah tells #Person1# that she can't afford a new house. #Person1# says #Person1#'s sister-in-law bought a cheap house and suggests Sarah should buy a house far from the city center.
