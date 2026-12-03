"""Prediction API tests."""
import pytest
import json
import io
import logging
from datetime import datetime

@pytest.fixture
def app():
    from app import create_app, db
    app = create_app('testing')
    with app.app_context():
        db.create_all()
        yield app
        db.drop_all()

@pytest.fixture
def client(app):
    return app.test_client()

@pytest.fixture
def auth_headers(client):
    client.post('/api/auth/register', json={
        'full_name': 'Test User', 'email': 't@t.com', 'password': 'Test@1234', 'confirm_password': 'Test@1234'
    })
    res = client.post('/api/auth/login', json={'email': 't@t.com', 'password': 'Test@1234'})
    return {'Authorization': f'Bearer {json.loads(res.data)["data"]["token"]}'}

def test_predict_no_image(client, auth_headers):
    res = client.post('/api/predict/image', headers=auth_headers)
    assert res.status_code == 400

def test_predict_invalid_extension(client, auth_headers):
    data = {'image': (io.BytesIO(b'fake'), 'test.pdf')}
    res = client.post('/api/predict/image', headers=auth_headers, data=data, content_type='multipart/form-data')
    assert res.status_code == 400

def test_get_predictions_empty(client, auth_headers):
    res = client.get('/api/predict/', headers=auth_headers)
    assert res.status_code == 200
    assert json.loads(res.data)['data']['total'] == 0

def test_missing_classifier_model_is_logged(app, caplog):
    from flask import current_app
    from app.services import prediction_service

    with app.app_context():
        current_app.config['MODEL_PATH'] = 'ml/saved_models/missing_classifier.h5'
        prediction_service.reset_model()
        with caplog.at_level(logging.ERROR):
            assert prediction_service.get_model() is None
        assert 'Configured classifier model not found' in caplog.text
        prediction_service.reset_model()

def test_default_model_includes_battery_and_rubber(app):
    from flask import current_app
    from app.services import prediction_service

    with app.app_context():
        current_app.config['MODEL_PATH'] = 'ml/saved_models/waste_classifier_10class_retrained_candidate.keras'
        prediction_service.reset_model()
        model = prediction_service.get_model()
        assert model is not None
        assert model.output_shape[-1] == len(prediction_service.CATEGORIES) == 10
        assert {'battery', 'rubber'} <= set(prediction_service.CATEGORIES)
        prediction_service.reset_model()

def test_reset_model_restores_fallback_thresholds():
    from app.services import prediction_service

    prediction_service.CONFIDENCE_THRESHOLD = 0.4
    prediction_service.MARGIN_THRESHOLD = 0.1
    prediction_service.reset_model()

    assert prediction_service.CONFIDENCE_THRESHOLD == 0.6
    assert prediction_service.MARGIN_THRESHOLD == 0.25

def test_default_model_uses_its_calibrated_thresholds(app):
    from flask import current_app
    from app.services import prediction_service

    with app.app_context():
        current_app.config['MODEL_PATH'] = 'ml/saved_models/waste_classifier_10class_retrained_candidate.keras'
        prediction_service.reset_model()
        assert prediction_service.calibrated_thresholds() == (0.75, 0.1)
        prediction_service.reset_model()

def test_prediction_serializes_all_confidences_as_percentages():
    from app.models.prediction import Prediction

    prediction = Prediction(
        id=1,
        user_id=1,
        image_filename='sample.jpg',
        predicted_category='cardboard',
        confidence=0.44,
        top_predictions=[
            {'category': 'cardboard', 'confidence': 0.44},
            {'category': 'paper', 'confidence': 0.31},
        ],
        created_at=datetime(2026, 1, 1),
    )

    result = prediction.to_dict()

    assert result['confidence'] == 44.0
    assert [item['confidence'] for item in result['top_predictions']] == [44.0, 31.0]
    prediction.confidence = 0.0
    assert prediction.to_dict()['confidence'] == 0.0

def test_predict_unauthenticated(client):
    res = client.post('/api/predict/image')
    assert res.status_code == 401
