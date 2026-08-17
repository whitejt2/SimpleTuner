const fs = require('fs');
const path = require('path');

describe('Trainer payload multi-value fields', () => {
    beforeAll(() => {
        delete window.TrainerUI;
        const source = fs.readFileSync(
            path.join(__dirname, '../../simpletuner/static/js/trainer.js'),
            'utf8',
        );
        window.eval(source);
    });

    beforeEach(() => {
        document.body.innerHTML = `
            <form id="trainer-form">
                <input type="checkbox" name="--sapiens2_dense_anchor_tasks" value="pose" checked>
                <input type="checkbox" name="--sapiens2_dense_anchor_tasks" value="seg">
                <input type="checkbox" name="--sapiens2_dense_anchor_tasks" value="normal">
                <input type="checkbox" name="--sapiens2_dense_anchor_tasks" value="pointmap" checked>
                <input type="checkbox" name="--sapiens2_dense_anchor_tasks" value="matting">
                <input type="checkbox" name="--gradient_checkpointing" value="true" checked>
            </form>
        `;
        delete window.Alpine.store;
    });

    test('preserves independently selected checkbox values in DOM order', () => {
        const trainer = Object.create(window.TrainerUI.prototype);
        trainer.form = document.getElementById('trainer-form');
        trainer.callbackUrl = 'http://localhost:8080';

        const payload = trainer.getPayload();

        expect(payload.trainer_config['--sapiens2_dense_anchor_tasks']).toEqual(['pose', 'pointmap']);
        expect(payload.trainer_config['--gradient_checkpointing']).toBe('true');
    });

    test('preserves repeated task values restored after their tab is unmounted', () => {
        document.body.innerHTML = `
            <form id="trainer-form">
                <input type="checkbox" name="--gradient_checkpointing" value="true" checked>
            </form>
        `;
        window.Alpine = {
            store: jest.fn(() => ({
                formValueStore: {
                    '--sapiens2_dense_anchor_tasks': {
                        kind: 'checkbox',
                        multi: true,
                        value: ['pose', 'pointmap'],
                    },
                },
                normalizeCheckboxFormData: jest.fn(),
                ensureCompleteFormData(formData) {
                    formData.append('--sapiens2_dense_anchor_tasks', 'pose');
                    formData.append('--sapiens2_dense_anchor_tasks', 'pointmap');
                },
                appendConfigValuesToFormData: jest.fn(),
                activeEnvironmentConfig: {},
            })),
        };
        const trainer = Object.create(window.TrainerUI.prototype);
        trainer.form = document.getElementById('trainer-form');
        trainer.callbackUrl = 'http://localhost:8080';

        const payload = trainer.getPayload();

        expect(payload.trainer_config['--sapiens2_dense_anchor_tasks']).toEqual(['pose', 'pointmap']);
    });
});
