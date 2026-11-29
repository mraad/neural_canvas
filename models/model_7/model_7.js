class Model_7 {
    constructor(para) {
        this.labels = ["apple","eye","cell phone","hat","face","moon","sun","cup","ice cream","pencil","ear","book","lollipop","leaf","t-shirt","car","palm tree","tree","line","mountain"];

        // JSON numbers the dense layers L3..L5 after the two conv layers; they are stored here as L2..L4.
        this.K1 = math.matrix(para.K1);
        this.c1 = math.matrix(para.b1);

        this.K2 = math.matrix(para.K2);
        this.c2 = math.matrix(para.b2);

        this.L2 = math.matrix(para.L3);
        this.b2 = math.matrix(para.b3);

        this.L3 = math.matrix(para.L4);
        this.b3 = math.matrix(para.b4);

        this.L4 = math.matrix(para.L5);
        this.b4 = math.matrix(para.b5);

        this.L1_n = [];
		this.L2_n = [];
		this.L3_n = [];

		this.dot_pos = 6;
		this.dot_num = 3;

		let y1 = 200, y2 = 200, y3 = 170;
		for (let i = 0; i < 15; i++) {this.L1_n.push([900,  y1]);y1 += 40;}

		for (let i = 0; i < 15; i++) {this.L2_n.push([1050,  y2]);y2 += 40;}

		for (let i = 0; i < 20; i++) { this.L3_n.push([1200, y3]); y3 += 33;}

        this.featureBoards = [];   // 1st conv after ReLU, 16 maps  (26x26)
		this.featureBoards2 = [];  // 2nd conv after ReLU, 32 maps  (11x11)

		let Y = 160;
		for (let i = 0; i < 16; i++) {
		    this.featureBoards.push(new MatrixBoard({ x: 500, y: Y, rows: 26, cols: 26, cellSize: 1.5 }));
		    Y += 40;
		}

		Y = 160;
		for (let i = 0; i < 16; i++) {
			let X = 670;
			for (let j = 0; j < 2; j++) {
				this.featureBoards2.push(new MatrixBoard({ x: X, y: Y, rows: 11, cols: 11, cellSize: 3.2 }));
				X += 60;
			}
		    Y += 40;
		}
    }

    // Forward pass only (no drawing). X1: 784x1 math.js matrix. Returns the 20 output probabilities.
    forward(X1) {
        const x = math.reshape(math.flatten(X1), [28, 28]).toArray();
        this.empty = x.every(row => row.every(v => v === 0));

        // Conv block 1: (28,28) -> (26,26,16) -> (13,13,16)
        this.conv1 = conv2d(x, this.K1, this.c1);
        this.convrelu1 = math.map(this.conv1, v => Math.max(0, v));
        this.pool1 = maxPool(this.convrelu1);

        // Conv block 2: (13,13,16) -> (11,11,32) -> (5,5,32)
        this.conv2 = conv2d(this.pool1, this.K2, this.c2);
        this.convrelu2 = math.map(this.conv2, v => Math.max(0, v));
        this.A1 = maxPool(this.convrelu2);

        // Dense block
        this.Z2 = math.add(math.multiply(this.L2, flattenHWC(this.A1)), this.b2);
        this.A2 = math.map(this.Z2, v => Math.max(0, v));
        this.A2_data = this.A2.toArray();

        this.Z3 = math.add(math.multiply(this.L3, this.A2), this.b3);
        this.A3 = math.map(this.Z3, v => Math.max(0, v));
        this.A3_data = this.A3.toArray();

        this.Z4 = math.add(math.multiply(this.L4, this.A3), this.b4);
        this.A4 = softmax(math.flatten(this.Z4));
        this.A4_data = this.A4.toArray();
        return this.A4_data;
    }

    // Copy the post-ReLU feature maps of the last forward pass into the boards.
    updateMaps() {
        this.featureBoards.forEach((b, i) => this.empty ? b.clear() : b.setMatrix(featureMap(this.convrelu1, i)));
        this.featureBoards2.forEach((b, i) => this.empty ? b.clear() : b.setMatrix(featureMap(this.convrelu2, i)));
    }

    draw(X1, cell_pos, show_lines, show_labels) {
        if (X1 !== this._lastX) {   // the board returns a new matrix only when the drawing changes
            this.forward(X1);
            this.updateMaps();
            this._lastX = X1;
        }
        const empty = this.empty;

        for (const b of this.featureBoards) b.draw();
        for (const b of this.featureBoards2) b.draw();

		push();
		if(show_labels){
			noFill();
			stroke("#D3DAD9");
			strokeWeight(2);
			rect(850,145,260,700,20,0,20,0);
			rect(450,145,150,700,0,20,0,20);
			rect(650,145,150,700,0,20,0,20);
		}

		
		stroke(255);
  		strokeWeight(0.1);

		push();
		fill("#09154050");
		rect(this.L1_n[0][0]-70/2,150,70,640,20,20,20,20);
		pop();

		push();
		fill("#21183250");
		rect(this.L2_n[0][0]-70/2,150,70,640,20,20,20,20);
		pop();

		pop();
		if(!empty && show_lines){
			drawLinks(this.L1_n, this.L2_n, this.A3_data, [255, 209, 209]);

			drawLinks(this.L2_n, this.L3_n, this.A4_data, [226, 62, 87]);
		}

		push();


		drawColumn(this.L1_n, this.A2_data, { rgb: [100, 100, 255], range: 12, radii: [20, 0, 20, 0], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L2_n, this.A3_data, { rgb: [255, 209, 209], range: 18, cap: 0.6, radii: [0, 20, 0, 20], dots: [this.dot_pos, this.dot_num] });

		drawColumn(this.L3_n, this.A4_data, { rgb: [255, 62, 87], range: 1, w: 60, h: 22, radii: [0, 20, 20, 20], size: 15 });

		pop();


		push()
		rectMode(CENTER,CENTER);
  		fill("#21212190");
  		stroke(255);
  		strokeWeight(0.1);
  		rect(1370,440,230,60,20,0,20,20);
  		if(!empty){
		    fill("#D3DAD9");
		    textSize(50);
  			noStroke();
		    textAlign(CENTER, CENTER);
		    text(this.labels[this.predict()],1370,430);
		}
	    pop();

	    if(show_labels){
			label("Fully Connected Layer",(2*850+260)/2,130);
		    label("1st Convolutional Layer",(2*450+150)/2,130);
		    label("16 Filters",(2*450+150)/2,830);
		    label("2nd Convolutional Layer",(2*650+150)/2,130);
		    label("32 Filters",(2*650+150)/2,830);
		    label("60 Neurons",(2*this.L1_n[0][0])/2,820);
		    label("40 Neurons",(2*this.L2_n[0][0])/2,820);
		    label("Prediction",(2*1370)/2,500, 20);

		    push();
			let info = "Trained using JAX (Python)\n" +
			             "Parameters: 56,120\n" +
			             "Test Accuracy: 96%\n" +
			             "Steps: 100,000 (batch 256)\n" +
			             "Loss Function: Cross-Entropy\n" +
			             "Optimizer: Mini-Batch Adam.";

			textSize(15); textAlign(CENTER, CENTER); fill(255); textLeading(25);
			if (!show_classes) text(info, 260, 690);   // the class list (H key) takes this space
			pop();

			push();
			textSize(20); textAlign(CENTER, CENTER); fill("#D3DAD9"); textLeading(18);
			text("Quick Draw!\n20 classes classification\nPress H for what you can draw", 270, 180);
			textLeading(30);
			pop();
		}

		if (show_classes) {   // the 20 things this model can recognize, in two columns below the board
			push();
			noStroke(); textAlign(CENTER, CENTER);
			fill("#D3DAD9"); textSize(17);
			text("You can draw:", 265, 600);
			fill(255); textSize(15);
			this.labels.forEach((name, i) => text(name, i < 10 ? 185 : 345, 630 + (i % 10) * 22));
			pop();
		}

        
    }

    predict() {
        return this.A4_data.indexOf(Math.max(...this.A4_data));
    }
}
