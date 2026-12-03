from app import db
from datetime import datetime


def _confidence_percentage(value):
    return round(value * 100, 2) if value is not None else None


class Prediction(db.Model):
    __tablename__ = 'predictions'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    image_filename = db.Column(db.String(255), nullable=False)
    image_path = db.Column(db.String(500))
    predicted_category = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    top_predictions = db.Column(db.JSON)  # [{category, confidence}, ...]
    is_confident = db.Column(db.Boolean, default=True)
    source = db.Column(db.String(20), default='upload')  # 'upload' or 'camera'
    weight_kg = db.Column(db.Float, default=0.0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        top_predictions = [
            {**prediction, 'confidence': _confidence_percentage(prediction.get('confidence'))}
            for prediction in (self.top_predictions or [])
        ]
        return {
            'id': self.id,
            'image_filename': self.image_filename,
            'predicted_category': self.predicted_category,
            'confidence': _confidence_percentage(self.confidence),
            'top_predictions': top_predictions,
            'is_confident': self.is_confident,
            'source': self.source,
            'weight_kg': self.weight_kg,
            'created_at': self.created_at.isoformat()
        }
