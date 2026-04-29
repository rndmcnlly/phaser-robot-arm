class RobotArm extends Phaser.Scene {
    constructor() {
        super("robotArm");

        this.colors = {
            joint: 0x909090,
            jointActive: 0xe0e04a,
            limb: 0x606060,
            targetIdle: 0xff0000,
            targetHit: 0x00ff00,
            hand: 0xffffff,
            handIK: 0xcc99ff,
        };

        this.segLen = 100;
    }

    create() {
        if (this.input.mouse) {
            this.input.mouse.disableContextMenu();
        }

        this.target = this.createTarget();
        this.hand = this.createArmWithHand();
    }

    createArmWithHand() {
        const shoulder = this.add.container(400, 300);

        const shoulderBlock = this.add.ellipse(0, 0, this.segLen * 0.25, this.segLen * 0.25, this.colors.joint);
        const shoulderLimb = this.add.rectangle(this.segLen / 2, 0, this.segLen, this.segLen * 0.25, this.colors.limb);
        shoulder.add([shoulderBlock, shoulderLimb]);

        const elbow = this.add.container(this.segLen, 0);

        const elbowBlock = this.add.ellipse(0, 0, this.segLen * 0.25, this.segLen * 0.25, this.colors.joint);
        const elbowLimb = this.add.rectangle(this.segLen / 2, 0, this.segLen, this.segLen * 0.25, this.colors.limb);
        elbow.add([elbowBlock, elbowLimb]);

        const hand = this.add.circle(this.segLen, 0, this.segLen * 0.08, this.colors.hand);
        elbow.add(hand);
        hand.setFillStyle(this.colors.hand);

        shoulder.add(elbow);

        this.setupJointClicking(shoulderBlock);
        this.setupJointClicking(elbowBlock);

        // One gradient descent step of inverse kinematics.
        // Minimize the loss L = |hand - target|² by nudging the two joint angles
        // in the direction that reduces L.
        const gradientDescentStepIK = (target) => {
            const { Vector2, DegToRad, RadToDeg } = Phaser.Math;

            // Read current joint angles in radians (Phaser stores them in degrees)
            const currentShoulder = DegToRad(shoulder.angle);
            const currentElbow    = DegToRad(elbow.angle);

            // --- Forward kinematics: compute where the hand currently is ---
            // The elbow rotates relative to the shoulder, so its world angle is the sum.
            // Each limb starts as a vector along +x with length ℓ, then .rotate(θ) applies
            // the 2D rotation matrix.
            const shoulderPlusElbow = currentShoulder + currentElbow;
            const upperArm = new Vector2(this.segLen, 0).rotate(currentShoulder);
            const forearm  = new Vector2(this.segLen, 0).rotate(shoulderPlusElbow);
            const handPos  = new Vector2(shoulder.x, shoulder.y).add(upperArm).add(forearm);

            // Error vector: how far the hand is from the target
            const error = handPos.clone().subtract(target);

            // --- Analytic Jacobian columns: partial derivatives of hand position w.r.t. each joint angle ---
            // Differentiating a rotated vector w.r.t. its angle rotates it another 90° (π/2):
            //   d/dθ (r·cosθ, r·sinθ) = (-r·sinθ, r·cosθ)
            // So each Jacobian column is just the corresponding limb vector rotated by +90°.
            const jShoulder = upperArm.clone().rotate(Math.PI / 2).add(forearm.clone().rotate(Math.PI / 2));
            const jElbow    = forearm.clone().rotate(Math.PI / 2);

            // --- Gradient of L w.r.t. each joint angle (chain rule: dL/dθ = 2·error·J_col) ---
            const shoulderGrad = 2 * error.dot(jShoulder);
            const elbowGrad    = 2 * error.dot(jElbow);

            // Learning rate scaled to arm length so the step size is proportional to the error.
            // As the hand nears the target, the error shrinks → gradient shrinks → step shrinks naturally.
            const learningRate = 1 / (2 * (this.segLen + this.segLen) * (this.segLen + this.segLen));

            // --- Gradient descent update: θ ← θ - α·∇L ---
            shoulder.setAngle(RadToDeg(currentShoulder - learningRate * shoulderGrad));
            elbow.setAngle(RadToDeg(currentElbow - learningRate * elbowGrad));
        };

        hand.setInteractive({ draggable: true, useHandCursor: true });
        this.input.setDraggable(hand);
        hand.on("dragstart", () => {
            hand.setFillStyle(this.colors.handIK);
        });
        hand.on("drag", (pointer) => {
            gradientDescentStepIK(pointer.positionToCamera(this.cameras.main));
        });
        hand.on("dragend", () => {
            hand.setFillStyle(this.colors.hand);
        });

        return hand;
    }

    createTarget() {
        return this.add.rectangle(180, 300, 100, 100, this.colors.targetIdle);
    }

    setupJointClicking(block) {
        block.setInteractive({ useHandCursor: true });

        block.on("pointerdown", (pointer) => {
            const joint = block.parentContainer;
            const isRightClick = pointer.rightButtonDown() || pointer.button === 2;
            const delta = (isRightClick ? -1 : 1) * 30;

            this.tweens.add({
                targets: joint,
                angle: joint.angle + delta,
                duration: 300,
                ease: "Sine.easeInOut",
                onStart: () => {
                    block.setFillStyle(this.colors.jointActive);
                },
                onComplete: () => {
                    block.setFillStyle(this.colors.joint);
                },
            });
        });
    }

    update() {
        const handPoint = this.hand.getWorldTransformMatrix().transformPoint(0, 0);
        const targetBounds = this.target.getBounds();
        const touchingTarget = Phaser.Geom.Rectangle.ContainsPoint(targetBounds, handPoint);
        this.target.setFillStyle(touchingTarget ? this.colors.targetHit : this.colors.targetIdle);
    }
}

const game = new Phaser.Game({
    scale: {
        mode: Phaser.Scale.FIT,
        autoCenter: Phaser.Scale.CENTER_BOTH,
        width: 800,
        height: 600
    },
    scene: [RobotArm],
    title: "Robot Arm (Inverse) Kinematics Demo",
});

