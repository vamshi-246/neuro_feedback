# Presentation script (about 8 minutes)

`[→]` means press next. Slide numbers match the animated deck.

---

**1. Title**
Good morning everyone. I'm G Sai Vamshi, and this is MSS Harshitha, and we did this project under Dr. Shubajit Roy Chowdhury, at SCEE, IIT Mandi. Our project is a small chip that looks at three electrodes on someone's head and tells you how much pain they're in: low, moderate or high. And the answer comes from an FPGA, not a computer.

**2. Objective**
Pain is something people *tell* us about. But some people can't: patients under anaesthesia, sedated patients, small children. Brain signals react to pain within a few hundred milliseconds, so the idea is to read them directly. `[→]` `[→]` The output is three grades, from a 0 to 10 scale. The input is just three electrodes and a stimulus marker. And one rule I set for myself: the chip must give exactly the same answer as the software.

**3. Why it's hard**
This is harder than it sounds. `[→]` Every brain is different, and people rate pain differently. `[→]` Laser power alone nearly predicts the rating, so I had to check the EEG adds something real. `[→]` And on a device, nobody cleans the data for you, and the signals are only microvolts.

**4. Data**
I used nine public laser-pain datasets: 678 people, 28,452 rated trials. `[→]` People are split into train, validation and test. The model never sees the validation people when it learns. `[→]` Each trial is three seconds of EEG: one before the laser, two after.

**5. Where we listen**
A research cap has 64 channels. `[→]` I asked: how few do we really need? `[→]` Three: Cz, C3 and C4. Using more didn't help. `[→]` Cz is at the top of the head, where the laser response is strongest, and twelve of the sixteen features come from it. `[→]` C3 and C4 add a few more. `[→]` So the novelty is this: a pain grade from three electrodes, on a small FPGA, tested on people the model never saw.

**6. From scalp to samples**
Here's the signal. Three wires, three traces. When the laser fires, the brain responds. `[→]` Every epoch is three thousand samples per channel. `[→]` Live, it flows from the amplifier to a laptop, to the ARM, to the FPGA.

**7. From raw epoch to 16 codes**
This is the part I like best. The raw signal is messy. `[→]` A filter cleans it, but it also *delays* it. `[→]` So we run the filter forward and then backward, and the delay cancels. `[→]` Now we can read the response: the dip, the peak, and how big the swing is. `[→]` Other frequency bands give the remaining features. `[→]` Finally each feature becomes a number from 0 to 255, so the chip only needs integers.

**8. The model**
The model is simple, on purpose. Sixteen numbers go in. `[→]` Each gets a code. `[→]` Each grade has its own weights; we multiply, add up. `[→]` The biggest total wins. Accuracy is 0.4384 on new people, against a chance level of 0.333.

**9. System architecture**
Here is how it all connects. The ARM does the cleaning, the FPGA does the classifying. `[→]` The laptop only forwards data. `[→]` And this live path ran on the board: 145 out of 145 results matched.

**10. RTL architecture**
This is the core inside the FPGA: a buffer, one shared filter, the feature block, the quantizer and the classifier, run by a small controller.

**11. Design choices**
Six choices keep the chip identical to the software. The main ones: the same forward-backward filter, no log or divide, and enough input precision. Lower precision actually flipped some results, so I tested it.

**12. Verification**
So how do I know it's identical? I checked every level against one reference model: software, simulation, the synthesised design, and finally the real chip. All matched.

**13. Implementation**
On the Zynq-7010 it uses 30% of the logic, a few DSP blocks, and decides in 46 milliseconds.

**14. ILA capture**
This is a real measurement from inside the chip: the classifier finishing its sums and giving the answer.

**15. On the board**
On the board, all 5,722 validation trials were bit-exact. `[→]` It also runs live in real time, with the ARM cleaning the signal.

**16. Comparison**
Papers report higher numbers, like 80 to 90 percent. But look at the columns: most are two classes, where chance is fifty percent, or they test on the same people. Mine is three classes, on people the model never saw. And I found no FPGA pain classifier in the literature.

**17. Toward a real device**
What's next for a real product? Today it needs a stimulus marker. `[→]` A short calibration on one person, just twenty stimuli, raises accuracy from 0.46 to 0.53. `[→]` And for ongoing pain, EEG tracks changes within a person, but only weakly.

**18. Specification**
Against my targets: accuracy, exact match, latency, fit and real-time are all met. One is open: working without a stimulus marker.

**19. What's next**
Next steps: calibration on the device, a streaming version, and eventually our own front end, with safety first.

**20. Conclusion**
To finish. `[→]` A pain classifier on a small FPGA. `[→]` Proven identical to the software on every trial. `[→]` A measured map of what a real device needs. `[→]` And honest open points. Thank you, we're happy to take questions.

**21–22. References** (keep on screen during questions; no need to read them)
All the papers and datasets we used are listed here. The key ones are the laser-evoked pain dataset by Zhao and colleagues, and Huang and colleagues' work on predicting pain from single-trial laser responses.
